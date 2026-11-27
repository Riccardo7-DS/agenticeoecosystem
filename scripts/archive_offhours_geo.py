"""Move geostationary rasters (and their quicklooks) whose slot is off a daytime grid into <cube>/rasters_offhours/.

Usage (from agenticeoecosystem/): python scripts/archive_offhours_geo.py [--apply] EVENT [EVENT ...]
Kept slots: hours FIRST..LAST UTC (inclusive) on a STEP-hour grid anchored at 00 UTC; default 8-18 every 2 h.
Without --apply only lists what would move. Reversible: move the files back and rerun the eventcube fetch stage.
"""
import argparse, re, shutil
from datetime import datetime, timedelta
from pathlib import Path

CUBES = Path("output/eventcube")
GEO = re.compile(r"_(SEVIRI|FCI)_[A-Z0-9]+_(\d{8}T\d{6})_")


def slot_hour(stamp):
    """Scan timestamp -> hour UTC of the nearest whole-hour slot."""
    t = datetime.strptime(stamp, "%Y%m%dT%H%M%S") + timedelta(minutes=30)
    return t.hour


def main():
    """Parse arguments and list or move the off-grid geostationary files of each event."""
    p = argparse.ArgumentParser()
    p.add_argument("events", nargs="+"); p.add_argument("--apply", action="store_true")
    p.add_argument("--hours", default="8-18"); p.add_argument("--step", type=int, default=2)
    a = p.parse_args(); first, last = map(int, a.hours.split("-"))
    keep = set(range(first, last + 1)) & set(range(0, 24, a.step))
    for ev in a.events:
        cube = CUBES / ev; moved = 0
        for tif in sorted((cube / "rasters").glob("*.tif")):
            m = GEO.search(tif.name)
            if not m or slot_hour(m.group(2)) in keep:
                continue
            moved += 1
            if a.apply:
                dest = cube / "rasters_offhours"; dest.mkdir(exist_ok=True)
                shutil.move(tif, dest / tif.name)
                png = cube / "quicklooks" / (tif.stem + ".png")
                if png.exists():
                    (dest / "quicklooks").mkdir(exist_ok=True); shutil.move(png, dest / "quicklooks" / png.name)
        kept = sum(1 for t in (cube / "rasters").glob("*.tif") if GEO.search(t.name))
        print(f"{ev:16} {'moved' if a.apply else 'would move'} {moved:4}  geo rasters left {kept}")


if __name__ == "__main__":
    main()
