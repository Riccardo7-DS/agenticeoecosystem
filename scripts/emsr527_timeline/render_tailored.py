"""Render the Data Tailor MSG crops (Aug 10-15, 12-hourly): IR3.9 brightness temperature, the EUMETSAT
Fire Temperature RGB and Natural Colour RGB, side by side, as an animated GIF plus a three-row overview strip."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np, xarray as xr
from PIL import Image
from satpy.readers.core.seviri import CALIB
from pyorbital.astronomy import cos_zen, sun_earth_distance_correction  # solar zenith, Earth-Sun distance (AU)

sys.path.insert(0, str(Path(__file__).parent))
from timeline import OUT, TILE, LABEL_H, stretch, to_tile, thermal_tile, draw_aoi, captioned

SRC = OUT / "msg_tailored"
DST = OUT / "msg_aug10-15_render"; DST.mkdir(exist_ok=True)
C1, C2 = 1.19104e-5, 1.43877        # Planck constants, mW m-2 sr-1 (cm-1)-4 and K cm
FIRE_RGB_RANGE = [(273.0, 350.0), (0.0, 60.0), (0.0, 60.0)]  # EUMETSAT recipe: K, %, %
NATURAL_RANGE = (0.0, 100.0)                                 # EUMETSAT natural colour: % for all three
NATURAL_GAMMA = 2.0                                          # display gamma (out = in ** (1/gamma)) to lift dark land
MIN_COS_SZA = np.cos(np.radians(85.0))                       # below 5 deg sun elevation -> masked (night)


def platform_id(ds):
    """Satpy CALIB key from the source product name (MSG1..MSG4 -> 321..324)."""
    return 320 + int(ds.attrs["EPCT_product_name"][3])


def radiance_to_bt(rad, pid):
    """Spectral radiance (mW m-2 sr-1 (cm-1)-1) -> IR3.9 brightness temperature (K), inverse Planck."""
    c = CALIB[pid]["IR_039"]
    t_eff = C2 * c["VC"] / np.log(1 + C1 * c["VC"] ** 3 / rad)
    return (t_eff - c["BETA"]) / c["ALPHA"]


def radiance_to_refl(rad, pid, band, when):
    """Radiance -> top-of-atmosphere reflectance (%), Earth-Sun distance corrected, no solar-zenith correction."""
    return np.pi * rad * 100.0 / CALIB[pid][band]["F"] * sun_earth_distance_correction(when) ** 2


def load(path):
    """One cropped NetCDF (+ its *_vis06.nc twin) -> (scan end time, BT K, fire RGB, sun-angle-corrected natural RGB); north up."""
    ds = xr.open_dataset(path)
    when = datetime.strptime(ds.attrs["EPCT_stop_sensing_time"], "%Y%m%dT%H%M%SZ")
    pid, flip = platform_id(ds), (lambda a: a[::-1] if ds.lat[0] < ds.lat[-1] else a)
    bt = flip(radiance_to_bt(ds["channel_4"].values, pid))
    nir = flip(radiance_to_refl(ds["channel_3"].values, pid, "IR_016", when))
    vis = flip(radiance_to_refl(ds["channel_2"].values, pid, "VIS008", when))
    rgb = np.stack([stretch(b, lo, hi) for b, (lo, hi) in zip((bt, nir, vis), FIRE_RGB_RANGE)], -1)
    vis06 = flip(radiance_to_refl(xr.open_dataset(path.with_name(path.stem + "_vis06.nc"))["channel_1"].values,
                                  pid, "VIS006", when))
    lon, lat = np.meshgrid(ds.lon.values, flip(ds.lat.values))
    mu = cos_zen(when, lon, lat)                          # cos(solar zenith) per pixel
    mu = np.where(mu >= MIN_COS_SZA, mu, np.nan)          # night / grazing sun -> NaN (black)
    natural = np.stack([stretch(b / mu, *NATURAL_RANGE) ** (1 / NATURAL_GAMMA) for b in (nir, vis, vis06)], -1)  # sun-angle corrected
    return when, bt, rgb, natural


def main():
    """Write the side-by-side GIF and the three-row strip (Aug 10-15)."""
    scenes = sorted((load(p) for p in sorted(SRC.glob("MSG_202108[1][0-5]T*.nc")) if not p.stem.endswith(("_vis06", "_hrv"))), key=lambda s: s[0])
    pairs = []
    for when, bt, rgb, natural in scenes:
        stamp = f"{when:%Y-%m-%d %H:%M} UTC"
        panels = [captioned(thermal_tile(bt), f"MSG SEVIRI IR3.9\n{stamp}"),
                  captioned(draw_aoi(to_tile(rgb)), f"MSG Fire Temperature RGB\n{stamp}"),
                  captioned(draw_aoi(to_tile(natural)), f"MSG Natural Colour RGB\n{stamp}")]
        pair = Image.new("RGB", (3 * TILE + 8, TILE + LABEL_H), "white")
        for k, p in enumerate(panels):
            pair.paste(p, (k * (TILE + 4), 0))
        pairs.append(pair)
        print(f"{stamp}  BT {np.nanmin(bt):.1f}-{np.nanmax(bt):.1f} K", flush=True)
    pairs[0].save(DST / "msg_aug10-15_ir039_firergb_natural.gif", save_all=True, append_images=pairs[1:],
                  duration=800, loop=0)
    row_h = TILE + LABEL_H + 4
    strip = Image.new("RGB", (len(pairs) * (TILE + 4) - 4, 3 * row_h - 4), "white")
    for i, p in enumerate(pairs):        # rows: IR3.9, fire RGB, natural colour RGB
        for k in range(3):
            strip.paste(p.crop((k * (TILE + 4), 0, k * (TILE + 4) + TILE, TILE + LABEL_H)), (i * (TILE + 4), k * row_h))
    strip.save(DST / "msg_aug10-15_strip.png")
    print("frames", len(pairs), "DONE")


if __name__ == "__main__":
    main()
