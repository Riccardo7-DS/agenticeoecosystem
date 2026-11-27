"""EMSR527_6, Aug 4-10 2021: the render_aug04_10 sensor x time grid plus a seventh row, the MSG SEVIRI HRV channel
(1 km broadband visible, sun-angle corrected), written to aug4-10_grid_extended.png. The six-row aug04-10_grid.png is
left untouched. Run from the repo root after `dt_msg.py --hrv --days=4-10`."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np, xarray as xr
from pyorbital.astronomy import cos_zen

sys.path.insert(0, str(Path(__file__).parent))
from timeline import stretch, to_tile, draw_aoi
from render_tailored import platform_id, radiance_to_refl, NATURAL_RANGE, NATURAL_GAMMA, MIN_COS_SZA
from render_aug04_10 import SRC, DST, DAYS, ROWS, sat_frames, msg_frames, grid

HRV_ROW = len(ROWS)                        # grid row index of the added HRV row
HRV_ROW_TITLE = "MSG SEVIRI HRV (1 km)"


def hrv_frames(days=DAYS):
    """MSG HRV crops within days -> list of (row, time, caption, tile); reflectance (%) / cos(solar zenith), night black."""
    out = []
    for p in sorted(SRC.glob("MSG_*_hrv.nc")):
        if not days[0] <= datetime.strptime(p.stem[4:12], "%Y%m%d").date() <= days[-1]:
            continue
        ds = xr.open_dataset(p).sortby("lat", ascending=False)                 # north up
        t = datetime.strptime(ds.attrs["EPCT_stop_sensing_time"], "%Y%m%dT%H%M%SZ")
        refl = radiance_to_refl(ds["hrv"].values, platform_id(ds), "HRV", t)
        lon, lat = np.meshgrid(ds.lon.values, ds.lat.values)
        mu = cos_zen(t, lon, lat)                                               # cos(solar zenith) per pixel
        mu = np.where(mu >= MIN_COS_SZA, mu, np.nan)                            # night / grazing sun -> NaN (black)
        grey = stretch(refl / mu, *NATURAL_RANGE) ** (1 / NATURAL_GAMMA)
        tile = draw_aoi(to_tile(np.repeat(grey[..., None], 3, -1)))
        out.append((HRV_ROW, t, f"MSG SEVIRI HRV\n{t:%Y-%m-%d %H:%M} UTC", tile))
    return out


def main():
    """Write the seven-row grid PNG into DST."""
    grid(sat_frames() + msg_frames() + hrv_frames(), ROWS + [HRV_ROW_TITLE]).save(DST / "aug4-10_grid_extended.png")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
