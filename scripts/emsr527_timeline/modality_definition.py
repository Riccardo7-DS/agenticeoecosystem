"""EMSR527_6 - dataset modality definition figure: one image of each modality of modality_analysis.py (the pass
nearest REFERENCE_TIME), without the cyan AOI outline, laid out in a square and labelled with satellite and instrument.
Writes output/emsr527_6_timeline/modality_analysis/modality_definition.png.
Usage, from agenticeoecosystem/ after the fetches listed in modality_analysis.py:
    modality_definition.py"""
import sys
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import timeline
# The render modules bind timeline.draw_aoi when they are imported, so the outline is switched off before importing them.
timeline.draw_aoi = lambda tile: tile
from modality_analysis import DST, MODALITIES, SURFACE, INK, collect_panels

REFERENCE_TIME = datetime(2021, 8, 8, 9, 0)        # UTC; mid-morning of a day the fire is visible in every optical sensor
LABELS = {"s2_rgb": "Sentinel-2 MSI", "s3_olci": "Sentinel-3 OLCI", "s3_slstr": "Sentinel-3 SLSTR",
          "msg_ir39": "MSG SEVIRI IR3.9", "msg_firetemp": "MSG SEVIRI Fire Temperature RGB",
          "msg_natcol": "MSG SEVIRI Natural Colour RGB", "msg_hrv": "MSG SEVIRI HRV", "s1_change": "Sentinel-1 C-SAR"}
TITLE = "Dataset modality definition"
LABEL_SIZE_PT, TITLE_SIZE_PT = 18, 26
PER_ROW, SLOT_SPAN = 3, 2                           # tiles per row; grid columns per tile (2, so a short row can be centred)
FIGURE_EDGE_IN = 16                                 # square figure edge (inches)


def nearest_panels():
    """One panel per modality, the acquisition nearest REFERENCE_TIME -> list of (modality key, tile), MODALITIES order."""
    panels = collect_panels()
    chosen = []
    for row, (key, *_) in enumerate(MODALITIES):
        own = [p for p in panels if p["row"] == row]
        if not own:
            raise FileNotFoundError(f"no {key} image found - run the fetches listed in modality_analysis.py")
        panel = min(own, key=lambda p: abs(p["time"] - REFERENCE_TIME))
        print(f"{key}: {panel['time']:%Y-%m-%d %H:%M} UTC", flush=True)
        chosen.append((key, panel["images"][min(1, len(panel["images"]) - 1)]))     # S1 panel = current pass
    return chosen


def plot(chosen):
    """Draw the tiles PER_ROW to a row (a short last row is centred), each under its label, and save the figure."""
    n_rows = -(-len(chosen) // PER_ROW)
    fig = plt.figure(figsize=(FIGURE_EDGE_IN, FIGURE_EDGE_IN), facecolor=SURFACE)
    slots = fig.add_gridspec(n_rows, PER_ROW * SLOT_SPAN, left=0.02, right=0.98, bottom=0.02, top=0.9, hspace=0.16, wspace=0.1)
    for i, (key, tile) in enumerate(chosen):
        r, c = divmod(i, PER_ROW)
        in_row = min(PER_ROW, len(chosen) - r * PER_ROW)
        start = c * SLOT_SPAN + PER_ROW - in_row                                    # shifts a short row to the centre
        ax = fig.add_subplot(slots[r, start:start + SLOT_SPAN])
        ax.imshow(tile, interpolation="nearest"); ax.set_axis_off()
        ax.set_title(LABELS[key], fontsize=LABEL_SIZE_PT, color=INK, pad=8)
    fig.suptitle(TITLE, fontsize=TITLE_SIZE_PT, color=INK, y=0.97)
    fig.savefig(DST / "modality_definition.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    plot(nearest_panels())
    print("DONE", flush=True)
