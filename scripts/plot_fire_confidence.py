"""
Plot a fire-confidence log as a confidence-vs-time chart. Two log formats
are read: the sequential log of agents/multi_agent_coordination.py
(run_sequential_fire_assessment) and the staged log of
agents/multi_agent_alert.py (fire_alert_log*.jsonl in an eventcube folder).

    uv run python scripts/plot_fire_confidence.py [log.jsonl] [out.png]

One marker per acquisition at its per-image confidence: triangles = polar
thermal, circles = polar optical, stars = geostationary, squares = SAR,
coloured by composite. The grey step line is the fused confidence. For an
alert log the per-image value is the confidence that the image shows fire
(100 minus the VLM's sureness on a "no fire" verdict), images the VLM could
not load are crosses on the fused line, and the alert threshold is drawn.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from agenticeoecosystem.definitions import ROOT_DIR

TIMELINE_DIR = Path(ROOT_DIR) / "output" / "emsr527_6_timeline" / "aug04-10"

# composite -> (sensor class, marker, colour, legend label, marker size in pt)
COMPOSITES = {
    "slstr_f1":     ("Thermal (polar)", "^", "#e34948", "Sentinel-3 SLSTR F1 3.7 µm (day)", 10),
    "slstr_s7":     ("Thermal (polar)", "^", "#8c2f5f", "Sentinel-3 SLSTR S7 3.7 µm (night)", 10),
    "s2rgb":        ("Optical (polar)", "o", "#4a3aa7", "Sentinel-2 true colour", 9),
    "olci":         ("Optical (polar)", "o", "#eda100", "Sentinel-3 OLCI natural colour", 9),
    "msg_ir39":     ("Geostationary",   "*", "#2a78d6", "SEVIRI IR3.9", 14),
    "msg_firetemp": ("Geostationary",   "*", "#eb6834", "SEVIRI Fire Temperature RGB", 14),
    "msg_natcol":   ("Geostationary",   "*", "#1baf7a", "SEVIRI Natural Colour RGB", 14),
    "fci_ir38":     ("Geostationary",   "*", "#2a78d6", "MTG FCI IR3.8", 14),
    "fci_natcol":   ("Geostationary",   "*", "#1baf7a", "MTG FCI Natural Colour RGB", 14),
    "s1_vvvh":      ("SAR (polar)",     "s", "#7a5c2e", "Sentinel-1 VV/VH false colour", 8),
}
# image-id fragment of an alert log -> composite (SLSTR is split by channel in _alert_records)
ALERT_COMPOSITES = {"MSI_RGB": "s2rgb", "OLCI_RGB": "olci", "SEVIRI_IR039": "msg_ir39",
                    "SEVIRI_NATCOL": "msg_natcol", "FCI_IR038": "fci_ir38",
                    "FCI_NATCOL": "fci_natcol", "SAR_VVVH": "s1_vvvh"}
EVIA_TITLE = "Fire confidence per satellite acquisition — Evia, 4–10 Aug 2021"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DODGE_PT = 11                         # horizontal spacing between coincident markers
DODGE_WINDOW = timedelta(hours=3)     # acquisitions this close count as coincident


def _alert_records(rows: list[dict]) -> list[dict]:
    """One record per step of an alert log, in the sequential log's shape:
    image_confidence becomes the confidence (%) that the image shows fire, or
    None when the VLM gave no usable verdict (image not loaded)."""
    readings = {r["step"]: r for r in rows if r["stage"] == "vlm_reading"}
    decisions = {r["step"]: r for r in rows if r["stage"] == "decision"}
    records = []
    for r in (r for r in rows if r["stage"] == "assessment"):
        reading, sure = readings[r["step"]], readings[r["step"]].get("image_confidence")
        fire = None if sure is None else sure if reading["fire_detected"] else 100 - sure
        if "SLSTR" in r["image_id"]:
            composite = "slstr_f1" if " F1 " in r["sensor"] else "slstr_s7"
        else:
            composite = next(c for key, c in ALERT_COMPOSITES.items() if key in r["image_id"])
        decision = decisions.get(r["step"], {})
        records.append({**r, "composite": composite, "image_confidence": fire,
                        "decision": decision.get("decision"), "alert_threshold": decision.get("alert_threshold")})
    return records


def load_records(path: Path) -> list[dict]:
    """Read the JSONL log (either format) as one record per acquisition, in
    time order. Sequential-log steps without a parsed image confidence are
    dropped; alert-log steps without one are kept (image not loaded)."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any("stage" in r for r in rows):
        records = _alert_records(rows)
    else:
        records = [r for r in rows if r.get("image_confidence") is not None]
    for r in records:
        r["t"] = datetime.strptime(r["acquired"], "%Y-%m-%d %H:%M UTC")
    return records


def alert_title(log_path: Path) -> str:
    """Chart title for an alert log, from the event.json next to it."""
    event = json.loads((log_path.parent / "event.json").read_text())
    return f"Fire confidence per satellite acquisition — {event['event']}, {event['name']}"


def dodge_offsets(records: list[dict]) -> list[float]:
    """Horizontal offset (points) per record so markers sharing a confidence
    value within DODGE_WINDOW sit side by side instead of on top of each other."""
    offsets = [0.0] * len(records)
    order = sorted(range(len(records)), key=lambda i: (records[i]["image_confidence"], records[i]["t"]))
    group: list[int] = []

    def flush():
        """Centre the current group of coincident markers on their shared position."""
        for k, i in enumerate(group):
            offsets[i] = (k - (len(group) - 1) / 2) * DODGE_PT

    for i in order:
        same = group and records[group[0]]["image_confidence"] == records[i]["image_confidence"] \
            and records[i]["t"] - records[group[0]]["t"] <= DODGE_WINDOW
        if not same:
            flush()
            group = []
        group.append(i)
    flush()
    return offsets


def plot(records: list[dict], out_path: Path, title: str = EVIA_TITLE) -> None:
    """Draw the confidence timeline and save it to out_path."""
    fig, ax = plt.subplots(figsize=(14, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    fused = [(r["t"], r["fused_confidence"]) for r in records if r.get("fused_confidence") is not None]
    ax.step(*zip(*fused), where="post", color=MUTED, lw=2, zorder=2)

    # Alert logs only: images with no verdict, the threshold, and the alert itself.
    unread = [r for r in records if r["image_confidence"] is None]
    records = [r for r in records if r["image_confidence"] is not None]
    ax.plot([r["t"] for r in unread], [r["fused_confidence"] for r in unread],
            marker="x", ms=8, mew=1.8, ls="none", color=INK, zorder=4)
    threshold = next((r["alert_threshold"] for r in records if r.get("alert_threshold") is not None), None)
    if threshold is not None:
        ax.axhline(threshold, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    for r in records:
        if r.get("decision") == "ALERT_GROUND":
            ax.annotate(f"Ground alerted\n{r['t']:%-d %b %H:%M} UTC, fused {r['fused_confidence']} %",
                        xy=(r["t"], r["fused_confidence"]), xytext=(-18, -150), textcoords="offset points",
                        ha="right", va="top", color=INK, fontsize=9.5,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1, "shrinkB": 8})

    for r, dx in zip(records, dodge_offsets(records)):
        _, marker, colour, _, size = COMPOSITES[r["composite"]]
        usable = r.get("evidence_usable") is not False
        shift = ScaledTranslation(dx / 72, 0, fig.dpi_scale_trans)
        ax.plot(r["t"], r["image_confidence"], marker=marker, ms=size, ls="none",
                mfc=colour if usable else SURFACE, mec=SURFACE if usable else colour,
                mew=1.2 if usable else 1.6, zorder=3, transform=ax.transData + shift)

    # Axes: confidence (%) against acquisition time (UTC), recessive grid.
    low = min(r["image_confidence"] for r in records)
    ax.set_ylim(max(-4, min(40, low - 10)), 104)
    ax.set_xlim(records[0]["t"].replace(hour=0, minute=0), records[-1]["t"].replace(hour=0, minute=0) + timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[12]))
    ax.set_ylabel("Confidence that a fire is active in the AOI (%)", color=MUTED)
    ax.set_xlabel("Acquisition time (UTC, ticks at 00:00)", color=MUTED)
    ax.grid(axis="both", which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    # Legend grouped by sensor class, then the two non-series encodings.
    handles, last_class = [], None
    for key, (cls, marker, colour, label, size) in COMPOSITES.items():
        if not any(r["composite"] == key for r in records):
            continue
        if cls != last_class:
            handles.append(Line2D([], [], ls="none", label=cls))
            last_class = cls
        handles.append(Line2D([], [], ls="none", marker=marker, ms=size, mfc=colour, mec=SURFACE, label=label))
    handles.append(Line2D([], [], ls="none", label="Other"))
    if any(r.get("evidence_usable") is False for r in records):
        handles.append(Line2D([], [], ls="none", marker="*", ms=14, mfc=SURFACE, mec=MUTED, mew=1.6,
                              label="Hollow = evidence flagged unusable"))
    handles.append(Line2D([], [], color=MUTED, lw=2, label="Fused confidence (all panels so far)"))
    if unread:
        handles.append(Line2D([], [], ls="none", marker="x", ms=8, mew=1.8, color=INK,
                              label="Image not loaded (no update)"))
    if threshold is not None:
        handles.append(Line2D([], [], color=INK, lw=1, ls=(0, (4, 3)), label=f"Alert threshold ({threshold} %)"))
    legend = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                       frameon=False, labelcolor=INK, handletextpad=0.6, labelspacing=0.7)
    for text, handle in zip(legend.get_texts(), handles):
        if handle.get_marker() == "None" and handle.get_linestyle() == "None":
            text.set_color(MUTED)
            text.set_fontweight("bold")

    fig.suptitle(title,
                 x=0.012, ha="left", color=INK, fontsize=14, fontweight="bold")
    per_image = ("each image's own confidence that it shows fire (100 minus the VLM's sureness on a "
                 "\"no fire\" verdict)" if threshold is not None else "the per-image confidence")
    ax.set_title(f"Markers show {per_image}; markers sharing a value close in "
                 "time are spread sideways.",
                 loc="left", color=MUTED, fontsize=9.5, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TIMELINE_DIR / "fire_confidence_log.jsonl"
    is_alert = log_path.name.startswith("fire_alert_log")
    default_name = f"{log_path.stem.replace('_log', '_confidence')}.png" if is_alert else "fire_confidence_timeline_5101648.png"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else log_path.with_name(default_name)
    plot(load_records(log_path), out, alert_title(log_path) if is_alert else EVIA_TITLE)
