"""EMSR527_6 timeline: crop MSG SEVIRI IR3.9 to the region, build a one-line 256x256 strip of every
image (S2, S1, S3 OLCI/SLSTR, MSG) in chronological order, and an animated GIF of the MSG scenes."""
import glob, json
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
import numpy as np, rasterio
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFont

OUT = Path("output/emsr527_6_timeline")
META = json.load(open(OUT / "meta.json"))
REGION, AOI = META["region"], META["aoi"]          # [W, S, E, N] in degrees
TILE, LABEL_H = 256, 34                            # tile edge and caption band height (px)
BT_RANGE_K = (280.0, 315.0)                         # shared 3.7-3.9 um brightness-temperature stretch (K)
F1_RANGE_K = (290.0, 350.0)                         # SLSTR F1 fire channel stretch (K); S7 saturates ~312 K
FONT = ImageFont.load_default(size=13)


def read_msg(path):
    """Load one SEVIRI .nat, resample IR_039 brightness temperature (K) onto a lat/lon grid over REGION."""
    import dask; dask.config.set(scheduler="synchronous")
    from satpy import Scene
    from pyresample import create_area_def
    area = create_area_def("region", "EPSG:4326", area_extent=REGION, resolution=0.03)  # ~3 km, native SEVIRI
    scn = Scene(reader="seviri_l1b_native", filenames=[path])
    scn.load(["IR_039"])
    bt = scn.resample(area, resampler="nearest")["IR_039"].values.astype(np.float32)
    ts = datetime.strptime(Path(path).name.split("-")[5][:14], "%Y%m%d%H%M%S")
    return ts, bt


def stretch(a, lo=None, hi=None, pct=(2, 98)):
    """Linear stretch to 0..1 using fixed bounds or percentiles of finite values."""
    if lo is None:
        lo, hi = np.nanpercentile(a, pct)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def to_tile(rgb01):
    """(H, W, 3) float 0..1 -> 256x256 PIL image; nearest when upsampling coarse data, Lanczos when downsampling."""
    img = Image.fromarray((np.nan_to_num(rgb01) * 255).astype(np.uint8))
    up = img.width < TILE or img.height < TILE
    return img.resize((TILE, TILE), Image.NEAREST if up else Image.LANCZOS)


def thermal_tile(bt, rng=BT_RANGE_K):
    """Brightness temperature (K) -> inferno-coloured tile (stretched over rng) with the burn AOI outlined."""
    return draw_aoi(to_tile(cm.inferno(stretch(bt, *rng))[..., :3]))


def draw_aoi(img):
    """Outline the EMSR527_6 AOI on a tile that spans REGION in lat/lon."""
    w, s, e, n = REGION
    fx = lambda lon: (lon - w) / (e - w) * TILE
    fy = lambda lat: (n - lat) / (n - s) * TILE
    ImageDraw.Draw(img).rectangle([fx(AOI[0]), fy(AOI[3]), fx(AOI[2]), fy(AOI[1])], outline=(0, 255, 255), width=2)
    return img


def captioned(img, text):
    """Stack a caption band on top of a tile."""
    out = Image.new("RGB", (TILE, TILE + LABEL_H), "white")
    out.paste(img, (0, LABEL_H))
    ImageDraw.Draw(out).multiline_text((4, 2), text, fill="black", font=FONT, spacing=2)
    return out


def optical_frames():
    """S2 true colour, S1 VV/VH composite, S3 OLCI false colour and SLSTR F1 -> list of (time, caption, tile)."""
    frames = []
    s2 = np.load(OUT / "s2_rgb.npz")
    for t, rgb in zip(s2["times"][0], s2["rgb"]):
        frames.append((datetime.fromisoformat(t), f"Sentinel-2 L2A RGB\n{t.replace('T', ' ')}",
                       to_tile(stretch(np.moveaxis(rgb, 0, -1)))))
    s1 = np.load(OUT / "s1.npz")
    for t, vv_vh in zip(s1["times"][0], s1["vvvh"]):
        db = 10 * np.log10(np.clip(vv_vh, 1e-4, None)) if np.nanmax(vv_vh) < 5 else vv_vh  # linear -> dB
        comp = np.stack([stretch(db[0]), stretch(db[1]), stretch(db[0] - db[1])], -1)
        frames.append((datetime.fromisoformat(t), f"Sentinel-1 VV/VH/ratio\n{t.replace('T', ' ')}", to_tile(comp)))
    for f in sorted(OUT.glob("S3*_olci.tif")):
        sat, stamp = f.stem.split("_")[:2]
        t = datetime.strptime(stamp, "%Y%m%dT%H%M%S")
        olci = np.moveaxis(rasterio.open(f).read(), 0, -1)
        frames.append((t, f"{sat} OLCI B08/B06/B04\n{t:%Y-%m-%d %H:%M}", draw_aoi(to_tile(stretch(olci)))))
        f1 = rasterio.open(OUT / f"{sat}_{stamp}_slstr_f1.tif").read(1).astype(np.float32)
        f1[f1 <= 0] = np.nan
        frames.append((t, f"{sat} SLSTR F1 3.7um\n{t:%Y-%m-%d %H:%M}", thermal_tile(f1, F1_RANGE_K)))
    return frames


def main():
    """Crop MSG, then write the timeline strip PNG and the MSG GIF."""
    cache = OUT / "msg_ir039_region.npz"
    if cache.exists():
        d = np.load(cache)
        msg = [(datetime.fromisoformat(t), b) for t, b in zip(d["times"], d["bt"])]
    else:
        with Pool(8) as p:
            msg = sorted(p.map(read_msg, sorted(glob.glob(str(OUT / "msg" / "*.nat")))))
    np.savez_compressed(OUT / "msg_ir039_region.npz", bt=np.stack([b for _, b in msg]),
                        times=np.array([t.isoformat() for t, _ in msg]), region=REGION)
    print("MSG crops", len(msg), msg[0][1].shape, flush=True)

    msg_frames = [(t, f"MSG SEVIRI IR3.9\n{t:%Y-%m-%d %H:%M}", thermal_tile(bt)) for t, bt in msg]
    frames = sorted(optical_frames() + msg_frames, key=lambda f: f[0])
    tiles = [captioned(img, cap) for _, cap, img in frames]
    gap = 4
    strip = Image.new("RGB", (len(tiles) * (TILE + gap) - gap, TILE + LABEL_H), "white")
    for i, t in enumerate(tiles):
        strip.paste(t, (i * (TILE + gap), 0))
    strip.save(OUT / "timeline_strip.png")
    print("strip", strip.size, len(tiles), "images", flush=True)

    gif = [captioned(img, cap) for _, cap, img in msg_frames]
    gif[0].save(OUT / "msg_ir039_animation.gif", save_all=True, append_images=gif[1:], duration=300, loop=0)
    print("gif", len(gif), "frames  DONE", flush=True)


if __name__ == "__main__":
    main()
