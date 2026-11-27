"""EMSR527_6, Aug 4-18 2021 - modality analysis: ask the VLM the same wildfire question about every image of every
modality (S2, S3 OLCI, S3 SLSTR, MSG IR3.9 / fire RGB / natural colour / HRV, S1), one image per request with no
memory between requests, then compare the modalities. Sentinel-1 is the exception in what is shown, not in what is
asked: radar cannot see flames or smoke, so the VLM gets the previous same-orbit pass, the current pass and their
change map, and judges the difference.
Writes into output/emsr527_6_timeline/modality_analysis/: modality_grid.png (8-row grid), panels/, results.jsonl,
summary.csv, modality_analysis.png.
Usage, from agenticeoecosystem/ after the fetches (fetch_s2s3.py, fetch_s2s3_aug11_18.py, fetch_s1.py and
dt_msg.py with and without --vis06 / --hrv for --days=4-18):
    modality_analysis.py [--reuse]      (--reuse = skip the VLM, rebuild summary and chart from results.jsonl)"""
import base64, csv, io, json, re, sys
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, rasterio, requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from timeline import OUT, TILE, BT_RANGE_K, F1_RANGE_K, stretch, to_tile
from render_aug04_10 import ROWS, GAP, sat_frames, msg_frames, grid
from render_aug04_10_extended import HRV_ROW_TITLE, hrv_frames

DST = OUT / "modality_analysis"; PANELS = DST / "panels"; PANELS.mkdir(parents=True, exist_ok=True)
RESULTS, SUMMARY = DST / "results.jsonl", DST / "summary.csv"
DAYS = [date(2021, 8, 4) + timedelta(days=i) for i in range(15)]       # Aug 4-18
# S2/S3 GeoTIFFs: the Aug 4-10 set, the Aug 11-18 set, and the two Aug 16 S3 passes of the original timeline
SAT_FOLDERS = (OUT / "aug04-10", DST / "optical", OUT)
# Same endpoint as agents/subagents/vlm_init.py (SSH port-forward); not imported from there because importing the
# subagents package starts every sub-agent's MCP tool discovery.
VLM_URL, VLM_MODEL = "http://localhost:18001/v1/chat/completions", "Qwen3-VL"
VLM_MAX_TOKENS, VLM_TIMEOUT_S = 400, 300

S1_ROW_TITLE = "Sentinel-1 VV/VH (burn AOI)"
S1_REVISIT = timedelta(days=6)                              # same relative orbit, S1A/S1B alternating
S1_MATCH_TOLERANCE = timedelta(minutes=5)                   # slack when pairing a pass with its previous revisit
VV_RANGE_DB, VH_RANGE_DB, RATIO_RANGE_DB = (-20.0, 0.0), (-26.0, -6.0), (0.0, 12.0)   # composite stretches
CHANGE_RANGE_DB = (-4.0, 4.0)                               # VH change shown on the change map

AOI_OUTLINED = "regional view about 150 km wide; the AOI is the small cyan rectangle near the centre"
AOI_WHOLE = "the whole image is the AOI (about 13 x 16 km); no rectangle is drawn"
THERMAL = ("Inferno colormap on a fixed {0:.0f}-{1:.0f} K brightness-temperature scale: black/purple = cold (cloud, sea), "
           "orange = warm land, compact bright yellow/white spot = thermal anomaly (active fire).")
# grid row -> (key, label, how to read it, where the AOI is); the SLSTR legend is filled in per channel
MODALITIES = [
    ("s2_rgb", "Sentinel-2 true colour (10 m)",
     "True colour. Smoke = grey/white haze or streaks; burned ground = dark brown/charcoal; cloud = opaque white.", AOI_WHOLE),
    ("s3_olci", "Sentinel-3 OLCI natural colour (300 m)",
     "Near-natural colour. Smoke = grey/white streak trailing downwind from a source; cloud = brighter, puffier, "
     "no common source; black = outside the swath.", AOI_OUTLINED),
    ("s3_slstr", "Sentinel-3 SLSTR 3.7 um (1 km)", None, AOI_OUTLINED),
    ("msg_ir39", "MSG SEVIRI IR3.9 (3 km, geostationary)", THERMAL.format(*BT_RANGE_K), AOI_OUTLINED),
    ("msg_firetemp", "MSG SEVIRI Fire Temperature RGB (3 km)",
     "Background dark red/brown (land) or black; active fire = bright red, then orange/yellow/white with intensity; "
     "cloud = bluish/whitish.", AOI_OUTLINED),
    ("msg_natcol", "MSG SEVIRI Natural Colour RGB (3 km)",
     "Visible/near-infrared composite: land green-brown, cloud cyan-white, smoke grey-blue haze; a black image was "
     "taken at night and shows nothing.", AOI_OUTLINED),
    ("msg_hrv", "MSG SEVIRI HRV broadband visible (1 km)",
     "Greyscale reflectance: sea dark, land mid-grey, cloud and smoke bright; smoke = streak trailing downwind from a "
     "source; a black image was taken at night and shows nothing.", AOI_OUTLINED),
    ("s1_change", "Sentinel-1 C-band radar change (10 m)",
     "Three images in order: (1) the previous pass on the same orbit, (2) the current pass - both false colour "
     "R=VV, G=VH, B=VV/VH - and (3) the change map, current minus previous VH backscatter on a fixed -4..+4 dB "
     "scale: red = backscatter dropped, blue = rose, white = unchanged. Radar sees through smoke and cloud but "
     "cannot see flames or heat, so a fire shows only as a change: a contiguous patch of land whose backscatter "
     "changed because the vegetation burned. Judge from the difference between the passes, not from either image "
     "alone; the sea is noisy in the change map and means nothing.", AOI_WHOLE),
]
S1_ROW = len(MODALITIES) - 1
SLSTR_LEGEND = {"F1": THERMAL.format(*F1_RANGE_K), "S7": THERMAL.format(*BT_RANGE_K)}
QUESTION = (
    "Question: does this show evidence of a wildfire in the AOI - active burning, smoke rising from it, or freshly "
    "burned ground?\nReply with one JSON object and nothing else:\n"
    '{"description": "<what is literally visible, one or two sentences>", "image_usable": true|false, '
    '"fire_evidence": true|false, "confidence": <0-100, your confidence that a wildfire is burning or has just '
    'burned in the AOI>, "evidence": [<any of "thermal_anomaly", "smoke", "burn_scar">]}')

SURFACE, INK, MUTED, GRID_COLOUR = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
UNUSABLE_COLOUR = "#b9b8b3"


def s1_backscatter_db(path):
    """One S1 GeoTIFF -> (2, TILE, TILE) VV and VH backscatter in dB, block-averaged in linear power to tame speckle."""
    power = rasterio.open(path).read().astype(np.float32)
    power[power <= 0] = np.nan                                              # no-data
    power = np.where(np.isnan(power), np.nanmedian(power, axis=(1, 2), keepdims=True), power)
    looks = [np.asarray(Image.fromarray(band).resize((TILE, TILE), Image.BOX)) for band in power]
    return 10 * np.log10(np.stack(looks))


def s1_composite(db):
    """(VV, VH) in dB -> false-colour tile, R=VV, G=VH, B=VV/VH."""
    vv, vh = db
    return to_tile(np.stack([stretch(vv, *VV_RANGE_DB), stretch(vh, *VH_RANGE_DB), stretch(vv - vh, *RATIO_RANGE_DB)], -1))


def s1_panels():
    """S1 passes inside DAYS -> panels whose images are [previous pass, current pass, VH change map]."""
    passes = {datetime.strptime(f.stem.split("_")[1], "%Y%m%dT%H%M%S"): f for f in (DST / "s1").glob("S1*_s1vvvh.tif")}
    out = []
    for t, path in sorted(passes.items()):
        if not DAYS[0] <= t.date() <= DAYS[-1]:
            continue
        previous = next(p for p in passes if abs(t - p - S1_REVISIT) < S1_MATCH_TOLERANCE)
        db_now, db_before = s1_backscatter_db(path), s1_backscatter_db(passes[previous])
        change = to_tile(cm.RdBu(stretch(db_now[1] - db_before[1], *CHANGE_RANGE_DB))[..., :3])
        caption = f"{path.stem[:3]} vs {previous:%m-%d %H:%M}\n{t:%Y-%m-%d %H:%M} UTC"
        out.append({"row": S1_ROW, "time": t, "caption": caption,
                    "images": [s1_composite(db_before), s1_composite(db_now), change]})
    return out


def collect_panels():
    """Every image of every modality, in acquisition order (ties in grid-row order)."""
    frames = sat_frames(SAT_FOLDERS) + msg_frames(DAYS) + hrv_frames(DAYS)
    panels = [{"row": row, "time": t, "caption": caption, "images": [tile]} for row, t, caption, tile in frames]
    return sorted(panels + s1_panels(), key=lambda p: (p["time"], p["row"]))


def save_panel(panel, index):
    """Write a panel's image(s) side by side as one PNG in PANELS and return its path."""
    images = panel["images"]
    sheet = Image.new("RGB", (len(images) * (TILE + GAP) - GAP, TILE), "white")
    for k, image in enumerate(images):
        sheet.paste(image, (k * (TILE + GAP), 0))
    path = PANELS / f"{index:02d}_{panel['time']:%Y%m%dT%H%M}_{MODALITIES[panel['row']][0]}.png"
    sheet.save(path)
    return path


def build_prompt(panel):
    """The per-image request: what the image is, how to read it, where the AOI is, then the shared QUESTION."""
    _, label, legend, aoi = MODALITIES[panel["row"]]
    legend = legend or SLSTR_LEGEND[next(ch for ch in SLSTR_LEGEND if ch in panel["caption"])]
    return (f"{label}, acquired {panel['time']:%Y-%m-%d %H:%M} UTC.\nHow to read it: {legend}\n"
            f"Area of interest (AOI): {aoi}.\n{QUESTION}")


def ask_vlm(prompt, images):
    """Send the images and the prompt as one stateless chat request; return the reply text. Raises on HTTP errors."""
    content = []
    for image in images:
        buffer = io.BytesIO(); image.save(buffer, "PNG")
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}})
    content.append({"type": "text", "text": prompt})
    body = {"model": VLM_MODEL, "temperature": 0, "max_tokens": VLM_MAX_TOKENS,
            "messages": [{"role": "user", "content": content}]}
    response = requests.post(VLM_URL, json=body, timeout=VLM_TIMEOUT_S)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def parse_reply(reply):
    """The JSON object in a VLM reply as a dict, or {} if there is none or it is malformed."""
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        return {}


def run_vlm(panels):
    """Ask the VLM about every panel; write and return one record per panel (also saves the panel PNGs)."""
    for stale in PANELS.glob("*.png"):
        stale.unlink()
    records = []
    for index, panel in enumerate(panels):
        reply = ask_vlm(build_prompt(panel), panel["images"])
        answer = parse_reply(reply)
        records.append({"modality": MODALITIES[panel["row"]][0], "acquired": f"{panel['time']:%Y-%m-%d %H:%M}",
                        "panel": str(save_panel(panel, index)), "parse_ok": bool(answer),
                        "image_usable": bool(answer.get("image_usable", False)),
                        "fire_evidence": bool(answer.get("fire_evidence", False)),
                        "confidence": answer.get("confidence"), "evidence": answer.get("evidence", []),
                        "description": answer.get("description"), "raw_reply": reply})
        print(f"{index + 1}/{len(panels)} {records[-1]['acquired']} {records[-1]['modality']}: "
              f"evidence={records[-1]['fire_evidence']} confidence={records[-1]['confidence']}", flush=True)
    RESULTS.write_text("".join(json.dumps(r) + "\n" for r in records))
    return records


def summarise(records):
    """Per-modality totals, in MODALITIES order; a 'day' counts once however many images saw the fire that day."""
    rows = []
    for key, label, _, _ in MODALITIES:
        own = [r for r in records if r["modality"] == key]
        seen = [r for r in own if r["fire_evidence"]]
        confidences = [r["confidence"] for r in own if r["confidence"] is not None]
        rows.append({"modality": key, "label": label, "images": len(own),
                     "usable": sum(r["image_usable"] for r in own), "with_fire_evidence": len(seen),
                     "days_observed": len({r["acquired"][:10] for r in own}),
                     "days_with_fire_evidence": len({r["acquired"][:10] for r in seen}),
                     "mean_confidence": round(float(np.mean(confidences)), 1) if confidences else None})
    with open(SUMMARY, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def plot(records, rows):
    """Left: every image as a dot (modality x time) coloured by VLM confidence. Right: days with fire evidence."""
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(17, 5.2), sharey=True, width_ratios=[3.2, 1], facecolor=SURFACE)
    y_of = {row["modality"]: i for i, row in enumerate(rows)}
    usable = [r for r in records if r["image_usable"] and r["confidence"] is not None]
    unusable = [r for r in records if r not in usable]
    when = lambda rs: [datetime.strptime(r["acquired"], "%Y-%m-%d %H:%M") for r in rs]
    if unusable:      # the VLM may call every image usable, in which case there is nothing to mark
        ax.scatter(when(unusable), [y_of[r["modality"]] for r in unusable], marker="x", s=36, color=UNUSABLE_COLOUR,
                   linewidths=1.2, label="judged unusable by the VLM")
        ax.legend(loc="lower left", bbox_to_anchor=(0, -0.24), frameon=False, labelcolor=MUTED, fontsize=9)
    dots = ax.scatter(when(usable), [y_of[r["modality"]] for r in usable], c=[r["confidence"] for r in usable],
                      cmap="YlOrRd", vmin=0, vmax=100, s=90, edgecolors=MUTED, linewidths=0.6)
    fig.colorbar(dots, ax=ax, pad=0.01, fraction=0.03).set_label("VLM confidence that a wildfire is present (%)", color=MUTED)
    ax.set_yticks(range(len(rows)), [row["label"] for row in rows], color=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Acquisition time (UTC), August 2021", color=MUTED)
    ax.set_title("What the VLM saw in each image", loc="left", color=INK, fontsize=11)

    bars.barh(range(len(rows)), [row["days_with_fire_evidence"] for row in rows], height=0.55, color="#2a78d6")
    for i, row in enumerate(rows):
        bars.text(row["days_with_fire_evidence"] + 0.15, i,
                  f"{row['days_with_fire_evidence']} days · {row['with_fire_evidence']}/{row['images']} images",
                  va="center", color=INK, fontsize=9)
    bars.set_xlim(0, len(DAYS) * 1.75); bars.set_xticks(range(0, len(DAYS) + 1, 3))
    bars.set_xlabel(f"Days with fire evidence (of {len(DAYS)})", color=MUTED)
    bars.set_title("Days on which it found the fire", loc="left", color=INK, fontsize=11)
    for axis in (ax, bars):
        axis.set_facecolor(SURFACE); axis.grid(axis="x", color=GRID_COLOUR, linewidth=0.8); axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"EMSR527_6 modality analysis, {DAYS[0]:%-d}-{DAYS[-1]:%-d %b %Y} - same wildfire question asked of every image",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(DST / "modality_analysis.png", dpi=160, facecolor=SURFACE)


def main():
    """Render the 8-row grid for DAYS, question the VLM (unless --reuse), then write the summary table and the chart."""
    if "--reuse" in sys.argv:
        records = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    else:
        panels = collect_panels()
        cells = [(p["row"], p["time"], p["caption"], p["images"][min(1, len(p["images"]) - 1)]) for p in panels]
        grid(cells, ROWS + [HRV_ROW_TITLE, S1_ROW_TITLE], DAYS).save(DST / "modality_grid.png")   # S1 cell = current pass
        records = run_vlm(panels)
    rows = summarise(records)
    plot(records, rows)
    for row in rows:
        print(row)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
