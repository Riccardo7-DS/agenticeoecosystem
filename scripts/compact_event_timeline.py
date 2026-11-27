"""
Compact an event timeline's raw full-disk MSG SEVIRI scenes (msg/*.nat,
~271 MB each) into one small NetCDF cropped to the event region, then
optionally delete the raw scenes.

    uv run python scripts/compact_event_timeline.py [event_dir ...] [--delete-originals]

With no event_dir, every output/*/ holding a meta.json and a msg/ folder is
processed. Each event gets <event_dir>/msg_region.nc with two groups:

    native   every SEVIRI pixel inside the region on its own geostationary
             grid (time, y, x) with 2-D lat/lon -- the lossless archive
    aligned  the same scenes nearest-neighbour resampled onto the regular
             1/30 deg lat/lon grid of the Data Tailor crops in msg_tailored/
             (time, lat, lon)

VIS/NIR channels are reflectance in %, IR/WV channels brightness temperature
in K. HRV is not kept. Raw scenes are only deleted with --delete-originals,
and only once the written file has been re-read and checked. Re-running adds
newly downloaded scenes to the existing file.
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

import dask
import numpy as np
import xarray as xr
from pyresample import create_area_def
from pyresample.geometry import AreaDefinition
from pyresample.kd_tree import resample_nearest
from satpy import Scene

from agenticeoecosystem.definitions import ROOT_DIR

OUTPUT_DIR = Path(ROOT_DIR) / "output"
CUBE_NAME = "msg_region.nc"
SATPY_READER = "seviri_l1b_native"
CHANNELS = ["VIS006", "VIS008", "IR_016", "IR_039", "WV_062", "WV_073",
            "IR_087", "IR_097", "IR_108", "IR_120", "IR_134"]
REFERENCE_CHANNEL = "IR_108"          # always valid day and night; used for the NaN check
GROUPS = ("native", "aligned")
GRID_STEP_DEG = 1 / 30                # lat/lon spacing of the Data Tailor crops
NEAREST_RADIUS_M = 6000               # search radius, ~1.5 SEVIRI pixels at mid-latitudes
COMPRESSION = {"zlib": True, "complevel": 4, "dtype": "float32"}
SCENE_TIME_PATTERN = re.compile(r"-(\d{14})\.\d+Z-")
BYTES_PER_MIB = 2**20
MIB_PER_GIB = 1024


def parse_scene_time(path: Path) -> np.datetime64:
    """Return the UTC sensing-end time encoded in a SEVIRI native file name."""
    match = SCENE_TIME_PATTERN.search(path.name)
    if not match:
        raise ValueError(f"No sensing time in file name: {path.name}")
    return np.datetime64(datetime.strptime(match.group(1), "%Y%m%d%H%M%S"), "ns")


def build_aligned_grid(region_deg: list[float]) -> AreaDefinition:
    """Build the regular lat/lon grid covering region_deg = [west, south, east, north]."""
    west, south, east, north = region_deg
    shape = (round((north - south) / GRID_STEP_DEG), round((east - west) / GRID_STEP_DEG))
    return create_area_def("event_grid", "EPSG:4326", area_extent=region_deg, shape=shape)


def to_dataset(stack: np.ndarray, units: dict[str, str], dims: tuple[str, str],
               coords: dict, time: np.datetime64) -> xr.Dataset:
    """Wrap a (rows, cols, channel) stack as a one-scene Dataset with a time axis."""
    variables = {ch: (dims, stack[..., i], {"units": units[ch]})
                 for i, ch in enumerate(CHANNELS)}
    return xr.Dataset(variables, coords=coords).expand_dims(time=[time])


def crop_scene(path: Path, region_deg: list[float], grid: AreaDefinition) -> dict[str, xr.Dataset]:
    """Read one raw scene and return its region crop per group (native, aligned)."""
    # Reader-keyed dict rather than a flat list + reader=: the flat form has
    # segfaulted satpy's native reader here (see servers/eumetsat/server.py).
    scene = Scene(filenames={SATPY_READER: [str(path)]})
    scene.load(CHANNELS)
    crop = scene.crop(ll_bbox=tuple(region_deg))
    stack = np.stack([crop[ch].values for ch in CHANNELS], axis=-1).astype("float32")
    units = {ch: crop[ch].attrs["units"] for ch in CHANNELS}
    native_area = crop[CHANNELS[0]].attrs["area"]
    time = parse_scene_time(path)

    lons, lats = native_area.get_lonlats()
    native = to_dataset(stack, units, ("y", "x"),
                        {"lat": (("y", "x"), lats), "lon": (("y", "x"), lons)}, time)
    resampled = resample_nearest(native_area, stack, grid,
                                 radius_of_influence=NEAREST_RADIUS_M, fill_value=np.nan)
    grid_lons, grid_lats = grid.get_lonlats()
    aligned = to_dataset(resampled, units, ("lat", "lon"),
                         {"lat": grid_lats[:, 0], "lon": grid_lons[0]}, time)
    # ascending latitude, matching the Data Tailor files
    return {"native": native, "aligned": aligned.sortby("lat")}


def load_cubes(path: Path) -> dict[str, xr.Dataset]:
    """Load every group of an existing cube file into memory."""
    return {group: xr.load_dataset(path, group=group) for group in GROUPS}


def write_cubes(cubes: dict[str, xr.Dataset], path: Path) -> None:
    """Write the groups to path atomically, checking the file on disk before the swap."""
    temporary_path = path.with_suffix(".tmp.nc")
    for index, (group, cube) in enumerate(cubes.items()):
        cube.to_netcdf(temporary_path, group=group, mode="a" if index else "w",
                       encoding={name: COMPRESSION for name in cube.data_vars})
    for group, written in load_cubes(temporary_path).items():
        xr.testing.assert_equal(written, cubes[group])
        if written[REFERENCE_CHANNEL].isnull().any():
            raise ValueError(f"{REFERENCE_CHANNEL} has missing pixels in group '{group}'")
    os.replace(temporary_path, path)


def compact_event(event_dir: Path, delete_originals: bool) -> None:
    """Add an event's raw scenes to its cube file; delete them if asked and verified."""
    raw_paths = sorted((event_dir / "msg").glob("*.nat"))
    if not raw_paths:
        print(f"{event_dir.name}: no raw scenes, nothing to do")
        return
    region_deg = json.loads((event_dir / "meta.json").read_text())["region"]
    grid = build_aligned_grid(region_deg)
    cube_path = event_dir / CUBE_NAME
    cubes = load_cubes(cube_path) if cube_path.exists() else {}
    stored_times = set(cubes["native"].time.values) if cubes else set()

    new_paths = [p for p in raw_paths if parse_scene_time(p) not in stored_times]
    if new_paths:
        # single-threaded: the native reader is not safe under dask's threaded scheduler
        with dask.config.set(scheduler="synchronous"):
            crops = [crop_scene(path, region_deg, grid) for path in new_paths]
        scenes = ([cubes] if cubes else []) + crops
        cubes = {group: xr.concat([s[group] for s in scenes], dim="time",
                                  coords="minimal", compat="override").sortby("time")
                 for group in GROUPS}
        write_cubes(cubes, cube_path)

    cube_mib = cube_path.stat().st_size / BYTES_PER_MIB
    raw_gib = sum(p.stat().st_size for p in raw_paths) / BYTES_PER_MIB / MIB_PER_GIB
    print(f"{event_dir.name}: {len(new_paths)} scenes added, "
          f"{cubes['native'].sizes['time']} stored in {CUBE_NAME} ({cube_mib:.1f} MiB)")
    if not delete_originals:
        print(f"  {len(raw_paths)} raw scenes kept ({raw_gib:.1f} GiB); "
              "pass --delete-originals to remove them")
        return
    for path in raw_paths:
        path.unlink()
    print(f"  deleted {len(raw_paths)} raw scenes, freed {raw_gib:.1f} GiB")


def find_event_dirs() -> list[Path]:
    """Return every output/ subfolder that has both a meta.json and a msg/ folder."""
    return sorted(d for d in OUTPUT_DIR.iterdir()
                  if (d / "meta.json").is_file() and (d / "msg").is_dir())


def main() -> None:
    """Parse the command line and compact each requested event."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("event_dirs", nargs="*", type=Path,
                        help="event timeline folders (default: all under output/)")
    parser.add_argument("--delete-originals", action="store_true",
                        help="delete msg/*.nat once the cube file is verified")
    args = parser.parse_args()
    for event_dir in args.event_dirs or find_event_dirs():
        compact_event(event_dir, args.delete_originals)


if __name__ == "__main__":
    main()
