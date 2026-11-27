#!/usr/bin/env python
"""
run_sentinel3_fetch_emsr859.py — Daily Sentinel-3 fetch for wildfire event
EMSR859_1 (Copernicus EMS activation covered by the ImpactMesh-Fire dataset,
data/ImpactMesh-Fire/data/S2L2A/EMSR859_1_18HYD_x*_y*_S2L2A.zarr.zip),
centred near 37.328S / 72.636W (south-central Chile, Biobio/Nuble
precordillera foothills). The centroid is the mean of ImpactMesh's own
per-tile `center_lat`/`center_lon` .zattrs across all 30 EMSR859_1 tiles
(not re-derived from the UTM x/y filename offsets) — matching the centroid
convention used by scripts/run_acquisition_coverage_emsr859.py, the sibling
TLE-sub-agent test for this same event.

The bbox fetched is a ~100 km x 100 km box around that centroid, still far
wider than the original ~13.5 km x 15.4 km event tile footprint, since
Sentinel-3's 300 m-1 km native resolution is built for wide-area coverage
rather than a single small burn scar.

The dataset's own per-tile `datetime` attribute gives ImpactMesh's fixed
4-step temporal structure (pre-month, pre-event, event, post-event) for
this AOI: 2025-11-23 / 2025-12-18 / 2026-01-22 / 2026-02-16 (all ~14:37-14:49
UTC Sentinel-2 acquisitions). t2 = 2026-01-22 is the event frame, so that's
the anchor date this script fetches Sentinel-3 around.

DAILY_WINDOW_START_HOUR/DAILY_WINDOW_HOURS below (12:00-16:00 UTC) were
determined empirically: an earlier version of this script scanned every
4-hour slice of the day (6 slices/day) and found that, for both OLCI and
SLSTR's daylight-only presets (true_color/false_color), only the
12:00-16:00 UTC slice ever returned a real scene, every single day in the
window — the other 5 slices consistently came back pure-black no-data
(this AOI's sun-synchronous daylight overpass just happens to fall there).
Sentinel-3's revisit isn't fine enough to need a finer scan than one
fetch/day, so this version fetches only that one daily window instead of
wastefully re-scanning all 6 and discarding 5.

This does NOT go through the ADK orchestrator/LLM — it calls the CDSE
sub-agent's fetch_sentinel3_olci/fetch_sentinel3_slstr tool functions
directly, in a plain Python loop, once per day in START_DATE-END_DATE (4
days, so 4 fetches per instrument, 8 total).

fetch_sentinel3_olci/_slstr's start_date/end_date only supported whole-day
granularity before this script's earlier revisit-scan version (helper.py
concatenated a fixed "T00:00:00Z"/"T23:59:59Z" onto whatever was passed) —
extended in src/agenticeoecosystem/servers/cdse_geocode/helper.py's
_fetch() to pass a full ISO 8601 datetime straight through when one is
given, which is what lets this script target a same-day sub-day window.

Known prerequisite: needs CDSE_CLIENT_ID / CDSE_CLIENT_SECRET in
agenticeoecosystem/.env (present as of this run) — no LLM/EVE/OpenAI
backend is needed since the orchestrator isn't used.

Logs go to logs/sentinel3_scan_emsr859_<timestamp>.log (via the project's
setup_logging) plus a JSON result file with the same timestamp. Images are
saved under output/emsr859_s3_scan/{olci,slstr}/.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from dotenv import load_dotenv
load_dotenv()

import logging
from agenticeoecosystem.utils.logging import setup_logging
from agenticeoecosystem.servers.cdse_geocode.helper import (
    fetch_sentinel3_olci,
    fetch_sentinel3_slstr,
)

logger = logging.getLogger(__name__)

# --- EMSR859_1 AOI, derived from the dataset's own tile metadata ----------
# Centroid is the mean of each EMSR859_1 tile's own `center_lat`/`center_lon`
# .zattrs (as recorded by ImpactMesh itself, not recomputed from the UTM x/y
# filename offsets): (-37.32818, -72.63606), south-central Chile (Biobio/Nuble
# precordillera foothills). Same convention as AOI_LAT/AOI_LON in
# scripts/run_acquisition_coverage_emsr859.py.
#
# Bbox is a ~100 km x 100 km box centred on that same point (+/-50 km, using
# 111.32 km/deg lat and 111.32*cos(lat) km/deg lon).
AOI_CENTER_LAT = -37.32818
AOI_CENTER_LON = -72.63606
AOI_BBOX = [-73.20091, -37.77734, -72.07121, -36.87902]  # west, south, east, north (~100x100 km)

# 100 km / 512 px = ~195 m/px.
OUTPUT_WIDTH = 512
OUTPUT_HEIGHT = 512

EVENT_DATE_UTC = "2026-01-22"  # ImpactMesh t2 (event) frame for EMSR859_1
START_DATE = "2026-01-20"
END_DATE = "2026-01-24"  # exclusive upper bound

# The one daylight-overpass window/day this AOI actually has data in
# (see docstring) — fetching outside it just wastes calls on no-data.
DAILY_WINDOW_START_HOUR = 12
DAILY_WINDOW_HOURS = 4

OUTPUT_DIR = _ROOT / "output" / "emsr859_s3_scan"


def _build_daily_windows() -> list[tuple[datetime, datetime]]:
    start = datetime.strptime(START_DATE, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(END_DATE, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    window = timedelta(hours=DAILY_WINDOW_HOURS)

    windows = []
    day = start
    while day < end:
        window_start = day + timedelta(hours=DAILY_WINDOW_START_HOUR)
        windows.append((window_start, window_start + window))
        day += timedelta(days=1)
    return windows


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch_one(fn, *, slice_start: datetime, slice_end: datetime, subdir: str, preset: str) -> dict:
    label = f"{slice_start:%Y%m%dT%H%M}Z_{slice_end:%Y%m%dT%H%M}Z"
    save_path = f"output/emsr859_s3_scan/{subdir}/{label}.jpg"
    entry = {
        "start_utc": _iso(slice_start),
        "end_utc": _iso(slice_end),
        "save_path": save_path,
    }
    try:
        res = fn(
            bbox=AOI_BBOX,
            start_date=_iso(slice_start),
            end_date=_iso(slice_end),
            preset=preset,
            width=OUTPUT_WIDTH,
            height=OUTPUT_HEIGHT,
            save_path=save_path,
        )
        entry["ok"] = True
        entry["saved_path"] = res.get("saved_path")
        entry["collection"] = res.get("collection")
    except Exception as e:
        entry["ok"] = False
        entry["error"] = str(e)
        logger.warning("Window %s failed for %s: %s", label, subdir, e)
    return entry


def _run(out_path: Path) -> None:
    windows = _build_daily_windows()
    logger.info("EMSR859_1 AOI bbox (~100x100 km): %s", AOI_BBOX)
    logger.info(
        "Fetching %s to %s, one %sh window/day starting %02d:00 UTC (%d days)",
        START_DATE, END_DATE, DAILY_WINDOW_HOURS, DAILY_WINDOW_START_HOUR, len(windows),
    )

    result = {
        "case": "EMSR859_1",
        "aoi_bbox": AOI_BBOX,
        "aoi_center_lat": AOI_CENTER_LAT,
        "aoi_center_lon": AOI_CENTER_LON,
        "event_date_utc": EVENT_DATE_UTC,
        "window_start_date": START_DATE,
        "window_end_date": END_DATE,
        "daily_window_start_hour": DAILY_WINDOW_START_HOUR,
        "daily_window_hours": DAILY_WINDOW_HOURS,
        "output_width": OUTPUT_WIDTH,
        "output_height": OUTPUT_HEIGHT,
        "olci": [],
        "slstr": [],
    }

    for window_start, window_end in windows:
        result["olci"].append(_fetch_one(
            fetch_sentinel3_olci,
            slice_start=window_start, slice_end=window_end,
            subdir="olci", preset="true_color",
        ))
        time.sleep(0.3)
        result["slstr"].append(_fetch_one(
            fetch_sentinel3_slstr,
            slice_start=window_start, slice_end=window_end,
            subdir="slstr", preset="false_color",
        ))
        time.sleep(0.3)

    n_olci_ok = sum(1 for e in result["olci"] if e["ok"])
    n_slstr_ok = sum(1 for e in result["slstr"] if e["ok"])
    logger.info(
        "Done: OLCI %d/%d days returned a scene, SLSTR %d/%d",
        n_olci_ok, len(windows), n_slstr_ok, len(windows),
    )

    out_path.write_text(json.dumps(result, indent=2, default=str))
    logger.info("Result written to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    setup_logging(log_file="sentinel3_scan_emsr859")

    logs_dir = Path.cwd() / "logs"
    logs_dir.mkdir(exist_ok=True)
    out_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = logs_dir / f"sentinel3_scan_emsr859_result_{out_timestamp}.json"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _run(out_path)


if __name__ == "__main__":
    main()
