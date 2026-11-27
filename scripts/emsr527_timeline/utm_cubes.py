"""EMSR527_6: put every modality on two aligned UTM 34N (EPSG:32634) grids and store each as one Zarr cube.
  aoi_10m.zarr      burn AOI, 10 m pixels, all eight products
  region_300m.zarr  REGION, 300 m pixels, the products of 300 m or coarser (S3 OLCI / SLSTR, MSG SEVIRI)
Both grids are the largest UTM rectangle inside their lon/lat box, with corners snapped to multiples of 3 km (region)
and 300 m (AOI), so the AOI is an exact pixel-aligned window of the region and 300 m / 1 km / 3 km pixels nest.
Each product is one variable with dims (time_<product>, band_<product>, y, x); no-data is NaN. MSG is stored
calibrated: brightness temperature (K) and top-of-atmosphere reflectance (%, not sun-angle corrected).
The sources are the existing lon/lat GeoTIFFs and Data Tailor NetCDFs; nothing is downloaded.
Run from agenticeoecosystem/ after the fetches listed in modality_analysis.py:    utm_cubes.py"""
import shutil, sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
import numpy as np, rasterio, rioxarray, xarray as xr  # rioxarray registers the .rio accessor
from affine import Affine
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).parent))
from timeline import OUT, REGION, AOI
from render_tailored import SRC as MSG_DIR, platform_id, radiance_to_bt, radiance_to_refl

DST = OUT / "utm_cubes"
CRS_SOURCE, CRS_UTM = "EPSG:4326", "EPSG:32634"            # every source file is lon/lat; target is UTM zone 34N
REGION_PIXEL_M, REGION_SNAP_M = 300, 3000                  # region grid: pixel size and corner multiple (m)
AOI_PIXEL_M, AOI_SNAP_M = 10, REGION_PIXEL_M               # AOI grid: corners on region pixel edges (m)
EDGE_SAMPLES = 101                                         # points per lon/lat box edge when projecting it to UTM
# same folders as modality_analysis.py (SAT_FOLDERS + its s1/), not imported from there to avoid its plotting imports
TIF_FOLDERS = (OUT / "aug04-10", OUT / "modality_analysis" / "optical", OUT / "modality_analysis" / "s1", OUT)
PASS_STAMP = "%Y%m%dT%H%M%S"                               # acquisition start in a pass name, e.g. S3A_20210804T090853
Frame = tuple[datetime, np.ndarray, Affine]                # acquisition time (UTC), (band, y, x) data, lon/lat transform


@dataclass(frozen=True)
class Grid:
    """A north-up pixel grid in CRS_UTM: upper-left corner (m), square pixel size (m) and shape (px)."""
    name: str
    west_m: float
    north_m: float
    pixel_m: int
    width: int
    height: int

    @classmethod
    def inside(cls, name: str, box_deg: list[float], pixel_m: int, snap_m: int) -> "Grid":
        """Largest UTM rectangle inside the lon/lat box [W, S, E, N] (deg), corners snapped inward to snap_m."""
        w, s, e, n = box_deg
        to_utm = Transformer.from_crs(CRS_SOURCE, CRS_UTM, always_xy=True).transform
        lon, lat = np.linspace(w, e, EDGE_SAMPLES), np.linspace(s, n, EDGE_SAMPLES)
        west_m = np.ceil(to_utm(np.full_like(lat, w), lat)[0].max() / snap_m) * snap_m
        east_m = np.floor(to_utm(np.full_like(lat, e), lat)[0].min() / snap_m) * snap_m
        south_m = np.ceil(to_utm(lon, np.full_like(lon, s))[1].max() / snap_m) * snap_m
        north_m = np.floor(to_utm(lon, np.full_like(lon, n))[1].min() / snap_m) * snap_m
        return cls(name, west_m, north_m, pixel_m, round((east_m - west_m) / pixel_m), round((north_m - south_m) / pixel_m))

    @property
    def transform(self) -> Affine:
        """Pixel -> UTM (m) affine transform of the grid."""
        return Affine(self.pixel_m, 0, self.west_m, 0, -self.pixel_m, self.north_m)

    def centres_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre coordinates (x eastings, y northings, north first) in metres."""
        return (self.west_m + (np.arange(self.width) + 0.5) * self.pixel_m,
                self.north_m - (np.arange(self.height) + 0.5) * self.pixel_m)


@dataclass(frozen=True)
class Product:
    """One cube variable: its band names, unit, native pixel size (m) and the loader of its source frames."""
    name: str
    bands: tuple[str, ...]
    units: str
    native_pixel_m: int
    load: Callable[[], list[Frame]]


def read_geotiffs(kind: str) -> list[Frame]:
    """Every <pass>_<kind>.tif in TIF_FOLDERS as a frame; values that are <= 0 or infinite (no data) become NaN."""
    frames = []
    for path in sorted(p for folder in TIF_FOLDERS for p in folder.glob(f"S*_{kind}.tif")):
        with rasterio.open(path) as src:
            data, transform = src.read().astype(np.float32), src.transform
        data[~np.isfinite(data) | (data <= 0)] = np.nan
        frames.append((datetime.strptime(path.stem.split("_")[1], PASS_STAMP), data, transform))
    return frames


def open_north_up(path: Path) -> xr.Dataset:
    """A Data Tailor NetCDF with latitude descending, so row 0 is the northern edge."""
    return xr.open_dataset(path).sortby("lat", ascending=False)


def ir39_bt_k(ds: xr.Dataset, path: Path, when: datetime) -> np.ndarray:
    """IR3.9 brightness temperature (K) of one MSG crop, as (1, y, x)."""
    return radiance_to_bt(ds["channel_4"].values, platform_id(ds))[None]


def seviri_refl_pct(ds: xr.Dataset, path: Path, when: datetime) -> np.ndarray:
    """VIS0.6 (from the *_vis06.nc twin), VIS0.8 and NIR1.6 reflectance (%) of one MSG crop, as (3, y, x)."""
    vis06 = open_north_up(path.with_name(path.stem + "_vis06.nc"))["channel_1"].values
    radiances = {"VIS006": vis06, "VIS008": ds["channel_2"].values, "IR_016": ds["channel_3"].values}
    return np.stack([radiance_to_refl(rad, platform_id(ds), band, when) for band, rad in radiances.items()])


def hrv_refl_pct(ds: xr.Dataset, path: Path, when: datetime) -> np.ndarray:
    """HRV reflectance (%) of one MSG HRV crop, as (1, y, x)."""
    return radiance_to_refl(ds["hrv"].values, platform_id(ds), "HRV", when)[None]


def read_msg(suffix: str, calibrate: Callable[[xr.Dataset, Path, datetime], np.ndarray]) -> list[Frame]:
    """Every MSG_<slot><suffix>.nc in MSG_DIR, calibrated, as a frame timed at the end of its scan."""
    frames = []
    for path in sorted(MSG_DIR.glob(f"MSG_*T????{suffix}.nc")):
        ds = open_north_up(path)
        when = datetime.strptime(ds.attrs["EPCT_stop_sensing_time"], "%Y%m%dT%H%M%SZ")
        lon_step_deg, lat_step_deg = float(ds.lon[1] - ds.lon[0]), float(ds.lat[0] - ds.lat[1])
        transform = from_origin(float(ds.lon[0]) - lon_step_deg / 2, float(ds.lat[0]) + lat_step_deg / 2,
                                lon_step_deg, lat_step_deg)                      # coordinates are pixel centres
        frames.append((when, calibrate(ds, path, when).astype(np.float32), transform))
    return frames


PRODUCTS = [
    Product("s2_rgb", ("B04", "B03", "B02"), "reflectance (0-1)", 10, lambda: read_geotiffs("s2rgb")),
    Product("s1_gamma0", ("VV", "VH"), "linear power", 10, lambda: read_geotiffs("s1vvvh")),
    Product("olci_rgb", ("B08", "B06", "B04"), "reflectance (0-1)", 300, lambda: read_geotiffs("olci")),
    Product("slstr_f1_bt", ("F1",), "K", 1000, lambda: read_geotiffs("slstr_f1")),
    Product("slstr_s7_bt", ("S7",), "K", 1000, lambda: read_geotiffs("slstr_s7")),
    Product("msg_ir39_bt", ("IR_039",), "K", 3000, lambda: read_msg("", ir39_bt_k)),
    Product("msg_refl", ("VIS006", "VIS008", "IR_016"), "%", 3000, lambda: read_msg("", seviri_refl_pct)),
    Product("msg_hrv_refl", ("HRV",), "%", 1000, lambda: read_msg("_hrv", hrv_refl_pct)),
]


def pick_resampling(native_pixel_m: int, grid: Grid) -> Resampling:
    """Nearest when the source is coarser than the grid (keeps measured values, e.g. hotspot peaks), else bilinear."""
    return Resampling.nearest if native_pixel_m > grid.pixel_m else Resampling.bilinear


def warp(frames: list[Frame], native_pixel_m: int, grid: Grid) -> np.ndarray:
    """Reproject every frame onto grid -> (time, band, y, x) float32; outside the source footprint is NaN."""
    cube = np.full((len(frames), frames[0][1].shape[0], grid.height, grid.width), np.nan, np.float32)
    for layer, (_, data, transform) in zip(cube, frames):
        reproject(data, layer, src_transform=transform, src_crs=CRS_SOURCE, src_nodata=np.nan,
                  dst_transform=grid.transform, dst_crs=CRS_UTM, dst_nodata=np.nan,
                  resampling=pick_resampling(native_pixel_m, grid), tolerance=0)    # 0 = exact coordinate transform
    return cube


def to_dataset(product: Product, frames: list[Frame], grid: Grid) -> xr.Dataset:
    """One product on one grid as a georeferenced single-variable dataset."""
    times = [when for when, _, _ in frames]
    if len(set(times)) != len(times):
        raise ValueError(f"{product.name}: two source files share an acquisition time")
    time_dim, band_dim = f"time_{product.name}", f"band_{product.name}"
    x_m, y_m = grid.centres_m()
    array = xr.DataArray(warp(frames, product.native_pixel_m, grid), dims=(time_dim, band_dim, "y", "x"),
                         coords={time_dim: np.array(times, "datetime64[ns]"), band_dim: list(product.bands), "y": y_m, "x": x_m},
                         attrs={"units": product.units, "native_pixel_m": product.native_pixel_m,
                                "resampling": pick_resampling(product.native_pixel_m, grid).name})
    return array.rio.write_crs(CRS_UTM).rio.write_transform(grid.transform).to_dataset(name=product.name)


def main() -> None:
    """Rebuild both cubes in DST from the source files, one product at a time."""
    grids = [Grid.inside("aoi_10m", AOI, AOI_PIXEL_M, AOI_SNAP_M), Grid.inside("region_300m", REGION, REGION_PIXEL_M, REGION_SNAP_M)]
    for grid in grids:
        shutil.rmtree(DST / f"{grid.name}.zarr", ignore_errors=True)
        print(grid, flush=True)
    for product in PRODUCTS:
        frames = sorted(product.load(), key=lambda frame: frame[0])
        if not frames:
            raise FileNotFoundError(f"{product.name}: no source files found")
        for grid in grids:
            if product.native_pixel_m < grid.pixel_m:
                continue                                   # 10 m products only cover the AOI
            dataset = to_dataset(product, frames, grid)
            # one acquisition per chunk; set on the variable because to_zarr(encoding=) would drop its grid_mapping
            dataset[product.name].encoding["chunks"] = (1,) + dataset[product.name].shape[1:]
            dataset.to_zarr(DST / f"{grid.name}.zarr", mode="a")
            print(f"{grid.name} {product.name} {dataset[product.name].shape}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
