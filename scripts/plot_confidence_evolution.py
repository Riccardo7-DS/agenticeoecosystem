"""
Presentation version of the fire-confidence timeline: the fused confidence as
the hero line on top, and below it one lane per sensor showing what each image
said (fire / no fire / not loaded). Reads the same logs as plot_fire_confidence.py.

    uv run python scripts/plot_confidence_evolution.py [log.jsonl] [out.png]
"""

import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_fire_confidence import COMPOSITES, TIMELINE_DIR, alert_title, load_records

SURFACE, INK, MUTED, FAINT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#a3a29c", "#e4e3df"
FUSED = "#2a78d6"                     # fused-confidence line and fill
FIRE, NO_FIRE = "#eb6834", "#52514e"  # per-image verdict in the evidence lanes
FIRE_CUTOFF = 50                      # per-image fire confidence (%) counted as "fire seen"


def lane_label(composite: str) -> str:
    """Sensor lane name; SLSTR day and night channels share one lane."""
    if composite.startswith("slstr"):
        return "Sentinel-3 SLSTR 3.7 µm"
    return "Sentinel-1 SAR" if composite == "s1_vvvh" else COMPOSITES[composite][3]


def plot(records: list[dict], out_path: Path, title: str) -> None:
    """Draw the fused-confidence panel and the sensor evidence lanes, save to out_path."""
    fig, (ax, lanes) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, facecolor=SURFACE,
                                    gridspec_kw={"height_ratios": [3.4, 0.9], "hspace": 0.08})
    for a in (ax, lanes):
        a.set_facecolor(SURFACE)
        a.tick_params(which="both", colors=MUTED, length=0)
        for side in a.spines.values():
            side.set_visible(False)

    times = [r["t"] for r in records]
    fused = [r["fused_confidence"] for r in records]
    end = times[-1] + timedelta(hours=3)
    threshold = next((r["alert_threshold"] for r in records if r.get("alert_threshold") is not None), None)
    alert = next((r for r in records if r.get("decision") == "ALERT_GROUND"), None)

    # Fused confidence: step line (held until the next image) with a light fill.
    xs, ys = times + [end], fused + [fused[-1]]
    ax.fill_between(xs, ys, step="post", color=FUSED, alpha=0.10, lw=0, zorder=1)
    ax.step(xs, ys, where="post", color=FUSED, lw=2.2, zorder=3)
    changed = [i for i, f in enumerate(fused) if i == 0 or f != fused[i - 1]]
    ax.plot([times[i] for i in changed], [fused[i] for i in changed], "o", ms=6.5,
            mfc=FUSED, mec=SURFACE, mew=1.5, zorder=4)
    for i in changed:
        below = i > 0 and fused[i] < fused[i - 1]
        ax.annotate(f"{fused[i]}", (times[i], fused[i]), xytext=(0, -13 if below else 8),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    fontsize=9, color=INK, zorder=5)

    if threshold is not None:
        ax.axhline(threshold, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(times[0], threshold + 1.5, f"Alert threshold {threshold} %", color=MUTED,
                fontsize=9, va="bottom", ha="left")
    if alert is not None:
        ax.plot(alert["t"], alert["fused_confidence"], marker="*", ms=17, mfc=FIRE, mec=SURFACE,
                mew=1.2, zorder=6)
        ax.annotate(f"Ground alerted {alert['t']:%-d %b %H:%M} UTC  ▸",
                    (alert["t"], alert["fused_confidence"]), xytext=(-34, 9), textcoords="offset points",
                    ha="right", va="bottom", fontsize=9.5, color=INK, fontweight="bold")

    ax.set_ylim(-6, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for a in (ax, lanes):
        a.grid(axis="x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    ax.set_axisbelow(True)
    ax.set_ylabel("Fused fire confidence", color=MUTED)

    # Evidence lanes: one row per sensor, one mark per image.
    order = ["MTG FCI IR3.8", "SEVIRI IR3.9", "Sentinel-3 SLSTR 3.7 µm", "Sentinel-1 SAR"]
    names = sorted(dict.fromkeys(lane_label(r["composite"]) for r in records),
                   key=lambda n: order.index(n) if n in order else len(order))
    row = {n: k for k, n in enumerate(reversed(names))}
    for r in records:
        y, conf = row[lane_label(r["composite"])], r["image_confidence"]
        if conf is None:
            lanes.plot(r["t"], y, "x", ms=7, mew=1.6, color=FAINT, zorder=3)
        else:
            colour = FIRE if conf >= FIRE_CUTOFF else NO_FIRE
            lanes.plot(r["t"], y, "o", ms=9, mfc=colour, mec=SURFACE, mew=1.5, zorder=3)
    lanes.set_yticks(range(len(names)), list(reversed(names)), fontsize=9)
    lanes.set_ylim(-0.7, len(names) - 0.3)
    for k in range(len(names)):
        lanes.axhline(k, color=GRID, lw=0.8, zorder=1)

    lanes.set_xlim(times[0].replace(hour=0, minute=0) + timedelta(hours=12), end + timedelta(hours=6))
    lanes.xaxis.set_major_locator(mdates.DayLocator())
    lanes.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    lanes.set_xlabel("Acquisition time (UTC)", color=MUTED)

    legend = [Line2D([], [], color=FUSED, lw=2.2, marker="o", ms=6, mec=SURFACE, label="Fused confidence"),
              Line2D([], [], ls="none", marker="o", ms=8, mfc=FIRE, mec=SURFACE, label="Image shows fire"),
              Line2D([], [], ls="none", marker="o", ms=8, mfc=NO_FIRE, mec=SURFACE, label="Image shows no fire"),
              Line2D([], [], ls="none", marker="x", ms=7, mew=1.6, color=FAINT, label="Image not loaded")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.012, 0.915), ncol=4, frameon=False,
               labelcolor=INK, fontsize=9.5, handletextpad=0.5, columnspacing=1.8)
    fig.suptitle(title, x=0.012, y=0.985, ha="left", color=INK, fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.83, bottom=0.1)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TIMELINE_DIR / "fire_confidence_log.jsonl"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else log_path.with_name("confidence_evolution.png")
    is_alert = log_path.name.startswith("fire_alert_log")
    plot(load_records(log_path), out, alert_title(log_path).replace("Fire confidence per satellite acquisition",
                                                                   "Fire confidence evolution")
         if is_alert else "Fire confidence evolution — Evia, 4–10 Aug 2021")
