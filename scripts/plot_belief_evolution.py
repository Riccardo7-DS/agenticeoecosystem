"""Small-multiple plot of belief (confidence that a fire is present) per run.

Works for E1 (`<cube>/full/e1_*`) and E0 (`<cube>/P1..P4/e0_*`) result layouts.
Events come from the experiment allowlist; only those with results are drawn.
Grid has 9 columns: fires with a NEG60 control first (row 1), remaining fires in
the following rows, and the controls in the last row under their matched fire.
x = belief-update index, y = fused belief after that update (%).
Marker colour = sensor family of the image behind the update.

Usage: python plot_belief_evolution.py <experiment dir> <run subdir> <out_stem>
  e.g. experiments/E1_v2 full  experiments/figures/belief_evolution/belief_evolution_E1_v2
       experiments/E0_v3 P2    experiments/figures/belief_evolution/belief_evolution_E0_v3_P2
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from agenticeoecosystem.experiment_events import NEGATIVE_EVENTS, POSITIVE_EVENTS

N_COLS = 9
FAMILY_COLOUR = {"Geostationary IR (SEVIRI/FCI)": "#2a78d6",
                 "Polar thermal (SLSTR)": "#eb6834",
                 "Optical (OLCI/MSI)": "#1baf7a"}
INK, MUTED, GRID, WRONG = "#0b0b0b", "#52514e", "#e4e3df", "#e34948"


def sensor_family(image_id: str) -> str:
    """Map an image id to its sensor family label."""
    if "SEVIRI" in image_id or "FCI" in image_id:
        return "Geostationary IR (SEVIRI/FCI)"
    if "SLSTR" in image_id:
        return "Polar thermal (SLSTR)"
    return "Optical (OLCI/MSI)"


def load_run(run_dir: Path) -> dict | None:
    """Read belief updates (image, belief %) and final decision of one run; None if absent."""
    logs = list(run_dir.glob("e*_log.jsonl"))
    results = list(run_dir.glob("e*_result.json"))
    if not logs or not results:
        return None
    updates = [(r["image_id"], float(r["belief_pct"]))
               for r in map(json.loads, logs[0].open())
               if r.get("stage") == "belief_update"]
    result = json.loads(results[0].read_text())
    return {"updates": updates, "decision": result.get("decision"),
            "n_images": result.get("images_inspected", 0)}


def draw_panel(ax, run: dict | None, title: str, is_fire: bool, x_max: int) -> None:
    """Draw one run's belief trajectory, titled with its decision (red if wrong)."""
    ax.set_ylim(-4, 104)
    ax.set_xlim(0.5, x_max + 0.5)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks(range(1, x_max + 1, max(1, x_max // 4)))
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    if run is None:
        ax.set_title(f"{title}\nno result", fontsize=8, color=MUTED, loc="left")
        return
    ups = run["updates"]
    if ups:
        xs = range(1, len(ups) + 1)
        ys = [b for _, b in ups]
        ax.plot(xs, ys, color=MUTED, lw=1.5, zorder=1)
        ax.scatter(xs, ys, s=46, zorder=2, edgecolors="white", linewidths=1.5,
                   c=[FAMILY_COLOUR[sensor_family(i)] for i, _ in ups])
    else:
        ax.text(0.5, 0.5, "no belief\nupdate", transform=ax.transAxes,
                ha="center", va="center", color=MUTED, fontsize=8)
    alerted = run["decision"] == "ALERT_GROUND"
    correct = alerted == is_fire
    verdict = ("ALERT" if alerted else "DROP") + ("" if correct else " ✗")
    ax.set_title(f"{title}\n{verdict} · {run['n_images']} img", fontsize=8,
                 color=INK if correct else WRONG, loc="left")


def layout(exp_dir: Path, run_sub: str) -> tuple[list[list[str | None]], list[str]]:
    """Return grid rows of cube names (None = empty slot) and the control cube list."""
    has = lambda c: (exp_dir / c / run_sub).is_dir()
    controls = [c for c in NEGATIVE_EVENTS if has(c)]
    paired = [c.removesuffix("NEG60") for c in controls]
    others = [c for c in POSITIVE_EVENTS if has(c) and c not in paired]
    fires = paired + others
    rows = [fires[i:i + N_COLS] for i in range(0, len(fires), N_COLS)]
    rows.append(controls)
    return [r + [None] * (N_COLS - len(r)) for r in rows], controls


def main(exp_dir: Path, run_sub: str, out_stem: str) -> None:
    """Build the grid and save PNG + PDF."""
    rows, controls = layout(exp_dir, run_sub)
    runs = {c: load_run(exp_dir / c / run_sub) for r in rows for c in r if c}
    x_max = max([4] + [len(r["updates"]) for r in runs.values() if r])
    fig, axes = plt.subplots(len(rows), N_COLS, sharey=True, squeeze=False,
                             figsize=(16, 2.3 * len(rows) + 0.8))
    n_wrong = {True: 0, False: 0}
    for r, row in enumerate(rows):
        for c, cube in enumerate(row):
            ax = axes[r, c]
            if cube is None:
                ax.set_visible(False)
                continue
            is_fire = cube not in controls
            run = runs[cube]
            if run and (run["decision"] == "ALERT_GROUND") != is_fire:
                n_wrong[is_fire] += 1
            draw_panel(ax, run, cube.replace("EMSR", "").replace("NEG60", " NEG60"),
                       is_fire, x_max)
        axes[r, 0].set_ylabel(("Controls (NEG60)" if r == len(rows) - 1 else "Fire cubes")
                              + "\nbelief (%)", fontsize=9, color=INK)
    n_fire = sum(c is not None for row in rows[:-1] for c in row)
    fig.supxlabel("Belief update #", fontsize=9, color=INK)
    handles = [Line2D([], [], marker="o", ls="", ms=7, mfc=col, mec="white", label=lab)
               for lab, col in FAMILY_COLOUR.items()]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Belief evolution per event — {exp_dir.name} {run_sub}   "
                 f"(missed fires {n_wrong[True]}/{n_fire}, false alarms "
                 f"{n_wrong[False]}/{len(controls)}; red title = wrong decision)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
