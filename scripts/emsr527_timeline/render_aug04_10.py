"""EMSR527_6, Aug 4-10 2021: a sensor x time grid (rows S2 / S3 OLCI / S3 SLSTR 3.7 um / MSG IR3.9 / MSG fire RGB /
MSG natural colour, sun-angle corrected; two columns per day, filled in time order per row), plus the MSG three-row strip and GIF.
The SLSTR row shows F1 for daytime passes and S7 for night passes (slstr_fire_channel), each on its own fixed stretch."""
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, rasterio
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from timeline import OUT, REGION, TILE, LABEL_H, FONT, BT_RANGE_K, F1_RANGE_K, stretch, to_tile, thermal_tile, draw_aoi, captioned
from agenticeoecosystem.utils import slstr_fire_channel
from render_tailored import load

SRC, DST = OUT / "msg_tailored", OUT / "aug04-10"
DAYS = [date(2021, 8, 4) + timedelta(days=i) for i in range(7)]
ROWS = ["Sentinel-2 L2A RGB (burn AOI)", "S3 OLCI B08/B06/B04", "S3 SLSTR 3.7um F1/S7",
        "MSG SEVIRI IR3.9", "MSG Fire Temperature RGB", "MSG Natural Colour RGB"]
GAP, HEAD_W = 4, 120                       # tile gap and row-title column width (px)
LON, LAT = (REGION[0] + REGION[2]) / 2, (REGION[1] + REGION[3]) / 2   # REGION centre (deg), for day/night
SLSTR_STRETCH_K = {"f1": F1_RANGE_K, "s7": BT_RANGE_K}                # fixed brightness-temperature stretch per channel


def sat_frames(folders=(DST,)):
    """S2 / S3 GeoTIFFs in folders -> list of (row, time, caption, tile)."""
    out = []
    for f in sorted(f for folder in folders for f in folder.glob("S*.tif")):
        sat, stamp, kind = f.stem.split("_", 2)
        t = datetime.strptime(stamp, "%Y%m%dT%H%M%S")
        if kind.startswith("slstr_") and kind[6:] != slstr_fire_channel(t, LON, LAT):
            continue                         # day: F1 (S7 saturates ~312 K); night: S7
        a = rasterio.open(f).read().astype(np.float32)
        if kind == "s2rgb":
            row, cap, img = 0, f"{sat} L2A RGB", to_tile(stretch(np.moveaxis(a, 0, -1)))
        elif kind == "olci":
            row, cap, img = 1, f"{sat} OLCI", draw_aoi(to_tile(stretch(np.moveaxis(a, 0, -1))))
        else:
            a[a <= 0] = np.nan
            ch = kind[6:]
            row, cap, img = 2, f"{sat} SLSTR {ch.upper()}", thermal_tile(a[0], SLSTR_STRETCH_K[ch])
        out.append((row, t, f"{cap}\n{t:%Y-%m-%d %H:%M} UTC", img))
    return out


def msg_frames(days=DAYS):
    """MSG crops within days -> list of (row, time, caption, tile) for the three MSG rows."""
    out = []
    for p in sorted(SRC.glob("MSG_*.nc")):
        if p.stem.endswith(("_vis06", "_hrv")) or not days[0] <= datetime.strptime(p.stem[4:12], "%Y%m%d").date() <= days[-1]:
            continue
        t, bt, rgb, natural = load(p)
        stamp = f"{t:%Y-%m-%d %H:%M} UTC"
        out += [(3, t, f"MSG SEVIRI IR3.9\n{stamp}", thermal_tile(bt)),
                (4, t, f"MSG Fire Temperature RGB\n{stamp}", draw_aoi(to_tile(rgb))),
                (5, t, f"MSG Natural Colour RGB\n{stamp}", draw_aoi(to_tile(natural)))]
    return out


def grid(frames, rows=ROWS, days=DAYS):
    """Place frames on the sensor x day grid (one row per title in rows, two cells per day of days, in time order); empty cells grey."""
    cell_w, cell_h = TILE + GAP, TILE + LABEL_H + GAP
    img = Image.new("RGB", (HEAD_W + 2 * len(days) * cell_w, LABEL_H + len(rows) * cell_h), "white")
    d = ImageDraw.Draw(img)
    for i, day in enumerate(days):
        d.text((HEAD_W + 2 * i * cell_w + 4, 8), f"{day:%a %d %b %Y}", fill="black", font=FONT)
    for r, name in enumerate(rows):
        y = LABEL_H + r * cell_h
        d.multiline_text((4, y + LABEL_H + TILE // 2 - 10), name.replace(" ", "\n", 2), fill="black", font=FONT)
        for c in range(2 * len(days)):
            d.rectangle([HEAD_W + c * cell_w, y + LABEL_H, HEAD_W + c * cell_w + TILE - 1, y + LABEL_H + TILE - 1], fill=(225, 225, 225))
    filled = {}                                    # (row, day) -> passes already placed
    for row, t, cap, tile in sorted(frames, key=lambda f: f[1]):
        day = (t.date() - days[0]).days
        k = filled.get((row, day), 0); filled[(row, day)] = k + 1
        if k > 1:
            print("more than two passes, not shown:", cap.replace("\n", " "), flush=True); continue
        img.paste(captioned(tile, cap), (HEAD_W + (2 * day + k) * cell_w, LABEL_H + row * cell_h))
    return img


def msg_strip(frames):
    """Three-row MSG strip (IR3.9 / fire RGB / natural colour) and a three-panel GIF, chronological."""
    times = sorted({t for _, t, _, _ in frames})
    tiles = {(r, t): captioned(tile, cap) for r, t, cap, tile in frames}
    row_h = TILE + LABEL_H + GAP
    strip = Image.new("RGB", (len(times) * (TILE + GAP) - GAP, 3 * row_h - GAP), "white")
    gif = []
    for i, t in enumerate(times):
        panel = Image.new("RGB", (3 * TILE + 2 * GAP, TILE + LABEL_H), "white")
        for k in range(3):
            strip.paste(tiles[(3 + k, t)], (i * (TILE + GAP), k * row_h))
            panel.paste(tiles[(3 + k, t)], (k * (TILE + GAP), 0))
        gif.append(panel)
    strip.save(DST / "msg_aug04-10_strip.png")
    gif[0].save(DST / "msg_aug04-10_ir039_firergb_natural.gif", save_all=True, append_images=gif[1:], duration=800, loop=0)
    print("MSG frames", len(times), flush=True)


def main():
    """Write the grid PNG, the MSG strip PNG and the MSG GIF into DST."""
    msg = msg_frames()
    msg_strip(msg)
    grid(sat_frames() + msg).save(DST / "aug04-10_grid.png")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
