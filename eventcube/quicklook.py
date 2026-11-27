"""Display side: one PNG per raster and the sensor x time grid. Reads the manifest only; no stretch is baked into the data."""
from datetime import timedelta

import numpy as np
import pandas as pd
import rasterio
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFont

TILE, LABEL_H, GAP, HEAD_W = 256, 34, 4, 120       # tile edge, caption band, gap, row-title column (px)
MAX_PER_DAY = 4                                    # grid columns per day are capped at this
BT_RANGE_K = (280.0, 315.0)                        # 3.7-3.9 um brightness temperature stretch
F1_RANGE_K = (290.0, 350.0)                        # SLSTR F1 fire channel stretch (S7 saturates near 312 K)
VV_RANGE_DB, VH_RANGE_DB, RATIO_RANGE_DB = (-20.0, 0.0), (-26.0, -6.0), (0.0, 12.0)
NATURAL_RANGE, NATURAL_GAMMA = (0.0, 100.0), 2.0   # reflectance % and display gamma
MAX_SUN_ZENITH_DEG = 85.0                          # solar products are shown black beyond this
AOI_COLOUR, EMPTY_COLOUR = (0, 255, 255), (225, 225, 225)
FONT = ImageFont.load_default(size=13)


def _stretch(a, low=None, high=None):
    """Linear stretch to 0..1 between fixed bounds, or between the 2nd and 98th percentile of the finite values."""
    if low is None:
        low, high = np.nanpercentile(a, (2, 98)) if np.isfinite(a).any() else (0, 1)
    return np.clip((a - low) / (high - low + 1e-9), 0, 1)


def _rgb(bands, row):
    """Three reflectance bands -> colour image with a joint percentile stretch."""
    return _stretch(np.moveaxis(bands[:3], 0, -1))


def _sentinel2_all_bands(bands, row):
    """ImpactMesh 12-band stack -> true colour (B04, B03, B02 are bands 3, 2, 1)."""
    return _stretch(np.moveaxis(bands[[3, 2, 1]], 0, -1))


def _thermal(bands, row):
    """Brightness temperature -> inferno. SLSTR BT37 (S7, F1): F1 by day because S7 saturates, S7 at night."""
    if row["product"] == "BT37" and row["sun_zenith_deg"] < 90:
        return cm.inferno(_stretch(bands[1], *F1_RANGE_K))[..., :3]
    return cm.inferno(_stretch(bands[0], *BT_RANGE_K))[..., :3]


def _natural_colour(bands, row):
    """NIR1.6 / VIS0.8 / VIS0.6 reflectance % -> EUMETSAT natural colour, sun-angle corrected; black at night."""
    if row["sun_zenith_deg"] > MAX_SUN_ZENITH_DEG:
        return np.zeros((*bands.shape[1:], 3))
    corrected = np.moveaxis(bands, 0, -1) / np.cos(np.radians(row["sun_zenith_deg"]))
    return _stretch(corrected, *NATURAL_RANGE) ** (1 / NATURAL_GAMMA)


def _radar(bands, row):
    """VV, VH -> false colour R=VV, G=VH, B=VV-VH in dB (linear power is converted first)."""
    if row["product"] == "VVVH":
        bands = 10 * np.log10(np.where(bands > 0, bands, np.nan))
    vv, vh = bands
    return np.stack([_stretch(vv, *VV_RANGE_DB), _stretch(vh, *VH_RANGE_DB), _stretch(vv - vh, *RATIO_RANGE_DB)], -1)


def _grey(bands, row):
    """Single band -> greyscale with a percentile stretch (burn mask, elevation)."""
    return np.repeat(_stretch(bands[0])[..., None], 3, -1)


RENDERERS = {"RGB": _rgb, "IML2A": _sentinel2_all_bands, "BT37": _thermal, "IR039": _thermal, "IR038": _thermal,
             "NATCOL": _natural_colour, "VVVH": _radar, "IMRTC": _radar, "BURNMASK": _grey, "ELEVATION": _grey}
# grid rows, top to bottom: (title, instrument, product)
GRID_ROWS = (("Sentinel-2 RGB (AOI)", "MSI", "RGB"), ("S3 OLCI B08/B06/B04", "OLCI", "RGB"),
             ("S3 SLSTR 3.7um F1/S7", "SLSTR", "BT37"), ("MSG SEVIRI IR3.9", "SEVIRI", "IR039"),
             ("MSG Natural Colour", "SEVIRI", "NATCOL"), ("MTG FCI IR3.8", "FCI", "IR038"),
             ("MTG Natural Colour", "FCI", "NATCOL"), ("Sentinel-1 VV/VH (AOI)", "SAR", "VVVH"))


def tile(event, row):
    """One manifest row -> TILE x TILE image; regional products get the AOI outlined."""
    with rasterio.open(event.out_dir / row["file"]) as tif:
        bands = tif.read().astype(np.float32)
    rgb = np.nan_to_num(RENDERERS[row["product"]](bands, row))
    image = Image.fromarray((rgb * 255).astype(np.uint8))
    scale = TILE / max(image.size)                           # keep the aspect ratio; a non-square AOI is letterboxed
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    fitted = image.resize(size, Image.NEAREST if scale > 1 else Image.LANCZOS)
    image = Image.new("RGB", (TILE, TILE), EMPTY_COLOUR)
    image.paste(fitted, ((TILE - size[0]) // 2, (TILE - size[1]) // 2))
    if row["grid"] == "region":
        x0, y0, x1, y1 = event.aoi.bounds
        to_px = lambda x, y: ((x - row["x_min"]) / (row["x_max"] - row["x_min"]) * TILE,
                              (row["y_max"] - y) / (row["y_max"] - row["y_min"]) * TILE)
        ImageDraw.Draw(image).rectangle([*to_px(x0, y1), *to_px(x1, y0)], outline=AOI_COLOUR, width=2)
    return image


def _captioned(image, text):
    """Tile with a two-line caption band above it."""
    out = Image.new("RGB", (TILE, TILE + LABEL_H), "white")
    out.paste(image, (0, LABEL_H))
    ImageDraw.Draw(out).multiline_text((4, 2), text, fill="black", font=FONT, spacing=2)
    return out


def render(event, window=None):
    """Write quicklooks/<name>.png for every raster and grid.png (rows = sensors, columns = days of the window)."""
    manifest = pd.read_parquet(event.out_dir / "manifest.parquet")
    folder = event.out_dir / "quicklooks"
    folder.mkdir(exist_ok=True)
    tiles = {}
    for index, row in manifest.iterrows():
        tiles[index] = tile(event, row)
        tiles[index].save(folder / (row["file"].split("/")[-1][:-4] + ".png"))

    start, end = (pd.Timestamp(t) for t in window or event.window)
    days = [start.date() + timedelta(days=i) for i in range((end.date() - start.date()).days + 1)]
    shown = manifest[(manifest.timestamp >= start) & (manifest.timestamp <= end)]
    rows = [(title, shown[(shown.instrument == instrument) & (shown["product"] == product)])
            for title, instrument, product in GRID_ROWS]
    rows = [(title, frame) for title, frame in rows if len(frame)]
    per_day = min(MAX_PER_DAY, max(frame.groupby(frame.timestamp.dt.date).size().max() for _, frame in rows))
    cell_w, cell_h = TILE + GAP, TILE + LABEL_H + GAP
    sheet = Image.new("RGB", (HEAD_W + per_day * len(days) * cell_w, LABEL_H + len(rows) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for d, day in enumerate(days):
        draw.text((HEAD_W + per_day * d * cell_w + 4, 8), f"{day:%a %d %b %Y}", fill="black", font=FONT)
    for r, (title, frame) in enumerate(rows):
        top = LABEL_H + r * cell_h
        draw.multiline_text((4, top + LABEL_H + TILE // 2 - 10), title.replace(" ", "\n", 2), fill="black", font=FONT)
        for c in range(per_day * len(days)):
            left = HEAD_W + c * cell_w
            draw.rectangle([left, top + LABEL_H, left + TILE - 1, top + LABEL_H + TILE - 1], fill=EMPTY_COLOUR)
        placed = {}
        for index, row in frame.sort_values("timestamp").iterrows():
            d = (row["timestamp"].date() - days[0]).days
            k = placed.get(d, 0)
            placed[d] = k + 1
            if k < per_day:
                caption = f"{row['satellite']} {row['instrument']} {row['product']}\n{row['timestamp']:%Y-%m-%d %H:%M} UTC"
                sheet.paste(_captioned(tiles[index], caption), (HEAD_W + (per_day * d + k) * cell_w, top))
    sheet.save(event.out_dir / "grid.png")
    return event.out_dir / "grid.png"
