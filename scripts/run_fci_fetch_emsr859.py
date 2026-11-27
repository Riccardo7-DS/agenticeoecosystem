#!/usr/bin/env python
"""
run_fci_fetch_emsr859.py — MTG FCI fetch for wildfire event EMSR859_1,
via the ADK orchestrator's eumetsat_agent sub-agent (not a direct library
call — unlike scripts/run_sentinel3_fetch_emsr859.py, this goes through the
same agent pipeline the "multi" pipeline mode uses in production, so each
fetch is one real LLM-mediated tool-call round trip).

AOI: same centroid as the sibling EMSR859_1 scripts — (-37.32818, -72.63606),
the mean of ImpactMesh's own per-tile center_lat/center_lon .zattrs across
all 30 EMSR859_1 tiles (south-central Chile, Biobio/Nuble precordillera
foothills). Bbox here is ~200 km x 200 km (bigger than the 100 km box the
Sentinel-3 script settled on), computed the same way (+/-100 km using
111.32 km/deg lat and 111.32*cos(lat) km/deg lon).

Window: 2026-01-20 to 2026-01-23 (4 days, same as the Sentinel-3 scripts),
6 observations/day at fixed hours 00/04/08/12/16/20 UTC — 24 fetches total.
Each is its own orchestrator call (AGENTICEO_SUBAGENTS=eumetsat, so only
eumetsat_agent is loaded) asking it to search then download
MTG-FCI-L1C-FDHSI (the L1C product with vis_04/vis_05/vis_06/vis_08 —
FDHSI, not HRFI, since those are the bands satpy's own "true_color"
composite for FCI needs) for that single day+hour, with read=true and
as_geotiff=true so the response includes per-band stats and a GeoTIFF path
per band.

IMPORTANT CAVEATS — read before using the output:
1. Neither eumetsat_agent nor the eumetsat-mcp tools it calls
   (search/download/read_eumetsat_product) build an RGB composite image.
   download_eumetsat_product/read_eumetsat_product only fetch raw chunk
   files and report per-band stats + one GeoTIFF per band (vis_04, vis_05,
   vis_06, vis_08 separately). Turning those into an actual true-color
   "image" (satpy has a native FCI true_color composite that needs exactly
   these 4 bands, see satpy/etc/composites/fci.yaml) is a separate
   post-processing step this script does NOT do — it only drives the
   fetch through the sub-agent, matching what was asked.
2. MTG-FCI-L1C-FDHSI/HRFI/SEVIRI are all geostationary at 0 deg longitude
   (or close to it — see _PRODUCT_SUBSATELLITE_LON in
   servers/eumetsat/server.py). This AOI (-37.3 lat, -72.6 lon) is a great-
   circle angular distance of ~76 deg from the sub-satellite point, versus
   the ~81.3 deg geometric visibility limit for a geostationary platform —
   technically inside the visible disk, but only barely: expect an extremely
   oblique viewing/solar geometry, heavily degraded effective resolution
   (pixel footprints many km wide instead of FCI's nominal ~1-2 km), and
   likely unusable VIS-band data. This is a fundamentally different
   situation from Sentinel-3/2 (which fly over the AOI), not a bug to fix.
3. Each of the 24 fetches is a full LLM tool-calling round trip through
   eumetsat_agent (needs a working EVE/OpenAI backend configured) plus a
   real MTG-FCI-L1C-FDHSI download (~60 chunk files per timeslot per the
   product's own chunking) — slower and heavier than the direct-library
   CDSE scripts. Consider a smaller pilot (edit HOURS_UTC/START_DATE/
   END_DATE down to one slot) before running the full 24.

Logs go to logs/fci_fetch_emsr859_<timestamp>.log (via the project's
setup_logging) plus a JSON result file with the same timestamp.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

os.environ.setdefault("AGENTICEO_SUBAGENTS", "eumetsat")

from dotenv import load_dotenv
load_dotenv()

import logging
from agenticeoecosystem.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# --- EMSR859_1 AOI — same centroid convention as the sibling scripts ------
# (mean of each EMSR859_1 tile's own center_lat/center_lon .zattrs, per
# scripts/run_sentinel3_fetch_emsr859.py and
# scripts/run_acquisition_coverage_emsr859.py).
AOI_CENTER_LAT = -37.32818
AOI_CENTER_LON = -72.63606
AOI_BBOX = [-73.76577, -38.2265, -71.50636, -36.42987]  # west, south, east, north (~200x200 km)

PRODUCT = "MTG-FCI-L1C-FDHSI"
BANDS = ["vis_04", "vis_05", "vis_06", "vis_08"]  # satpy's FCI true_color composite prerequisites

EVENT_DATE_UTC = "2026-01-22"  # ImpactMesh t2 (event) frame for EMSR859_1
START_DATE = "2026-01-20"
END_DATE = "2026-01-23"  # inclusive last day
HOURS_UTC = [0, 4, 8, 12, 16, 20]  # 6 observations/day

_QUERY_TEMPLATE = """\
This is a fetch task for the eumetsat_agent, not an image-analysis task — \
no FEATURES ANALYSIS section is required.

TARGET: a ~200 km x 200 km AOI centred on wildfire event EMSR859_1 \
(south-central Chile), bbox=[west={w}, south={s}, east={e}, north={n}] in \
WGS-84, centred at latitude {lat}, longitude {lon}.

WINDOW: exactly one observation on {date}, at start_hour={hour} UTC \
(interval_minutes=10, observations_per_day=1) — i.e. only the single \
MTG-FCI-L1C-FDHSI repeat-cycle slot starting at {hour:02d}:00 UTC on this \
date, not the whole day.

TASK:
1. Call search_eumetsat_products with product="{product}", \
start_date="{date}T00:00:00", end_date="{date}T23:59:59", bbox={bbox} to \
confirm how many products match.
2. If at least one product matches, call download_eumetsat_product with \
product="{product}", start_date="{date}T00:00:00", end_date="{date}T23:59:59", \
bbox={bbox}, observations_per_day=1, start_hour={hour}, interval_minutes=10, \
method="datastore", read=true, bands={bands}, as_geotiff=true. You MUST \
actually make these tool calls and read their results before answering — \
never write "I will now fetch..." as a substitute for calling them.
3. Report: the product count from step 1; whether download succeeded; the \
`new_files` list and `output_dir`; and, from the `read` result, each \
requested band's shape/min/max/mean and its `geotiff_paths` entry.
4. If zero products matched, state that plainly rather than guessing or \
retrying with different parameters.

Do not guess or fabricate any of the above — report only what the tool \
responses actually contained.
"""


def _build_query(date: str, hour: int) -> str:
    return _QUERY_TEMPLATE.format(
        w=AOI_BBOX[0], s=AOI_BBOX[1], e=AOI_BBOX[2], n=AOI_BBOX[3],
        lat=AOI_CENTER_LAT, lon=AOI_CENTER_LON,
        date=date, hour=hour, product=PRODUCT, bbox=AOI_BBOX, bands=BANDS,
    )


def _daily_dates(start_date: str, end_date: str) -> list[str]:
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    dates = []
    d = start
    while d <= end:
        dates.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    return dates


async def _run(m, out_path: Path) -> None:
    dates = _daily_dates(START_DATE, END_DATE)
    logger.info("EMSR859_1 AOI bbox (~200x200 km): %s", AOI_BBOX)
    logger.info(
        "Fetching %s to %s, hours %s UTC (%d fetches)",
        START_DATE, END_DATE, HOURS_UTC, len(dates) * len(HOURS_UTC),
    )

    result = {
        "case": "EMSR859_1",
        "aoi_bbox": AOI_BBOX,
        "aoi_center_lat": AOI_CENTER_LAT,
        "aoi_center_lon": AOI_CENTER_LON,
        "event_date_utc": EVENT_DATE_UTC,
        "product": PRODUCT,
        "bands": BANDS,
        "window_start_date": START_DATE,
        "window_end_date": END_DATE,
        "hours_utc": HOURS_UTC,
        "fetches": [],
    }

    for date in dates:
        for hour in HOURS_UTC:
            query = _build_query(date, hour)
            logger.info("Querying eumetsat_agent for %s %02d:00 UTC", date, hour)
            entry = {"date": date, "hour_utc": hour}
            try:
                raw = await m.get_ans_tool_path(query)
                entry.update(json.loads(raw))
            except Exception as e:
                logger.error("FAILED for %s %02d:00 UTC: %s", date, hour, e)
                entry["error"] = str(e)
            result["fetches"].append(entry)

    out_path.write_text(json.dumps(result, indent=2, default=str))
    logger.info("Result written to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    setup_logging(log_file="fci_fetch_emsr859")

    logs_dir = Path.cwd() / "logs"
    logs_dir.mkdir(exist_ok=True)
    out_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = logs_dir / f"fci_fetch_emsr859_result_{out_timestamp}.json"

    # Imported here (synchronous context, after AGENTICEO_SUBAGENTS is set and
    # logging is configured) because the module itself calls asyncio.run() at
    # import time to set up its session — nesting that inside our own running
    # event loop would raise.
    from agenticeoecosystem.agents import multi_agent_coordination as m

    asyncio.run(_run(m, out_path))


if __name__ == "__main__":
    main()
