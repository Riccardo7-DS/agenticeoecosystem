"""
run_virtual_lab_example.py — End-to-end Virtual Lab run on the EMSR859_1 wildfire.

Asks the lab (PI, thermal/optical/SAR specialists, Scientific Critic,
Experiment Designer, all on EVE_ENDPOINT) which sensor combination best
constrains ignition time and burned area for EMSR859_1, and how to
discriminate the competing hypotheses. Plan-only: specialists may query
catalogs, overpass predictions and literature through the existing
sub-agents, but no data is downloaded.

AOI and event window are the ones in scripts/run_acquisition_coverage_emsr859.py
(derived from the ImpactMesh-Fire EMSR859_1 S2L2A tile metadata).

Writes logs/virtual_lab_emsr859_result_<timestamp>.json with the final answer,
the full LabRecord and the ledger.

Run:
    uv run python scripts/run_virtual_lab_example.py [--rounds 2] [--sequential]
Lab settings can also be set via VIRTUAL_LAB_* env vars (see virtual_lab/config.py).
"""

import argparse
import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agenticeoecosystem.utils.logging import setup_logging

EVE_MODEL = "EVE-Instruct"


def force_eve(model: str = EVE_MODEL) -> None:
    """Run every lab participant and sub-agent on the EVE endpoint, whatever the shell says
    (a leftover MULTI_AGENT_PROVIDER=vllm once sent sub-agents to a local Qwen server).
    Must run before any agent module is imported: llm_init reads these at import time."""
    if not os.getenv("EVE_ENDPOINT"):
        raise SystemExit("EVE_ENDPOINT is not set (check .env).")
    os.environ["MULTI_AGENT_PROVIDER"] = "eve"
    os.environ["MULTI_AGENT_MODEL"] = model
    os.environ["VIRTUAL_LAB_MODEL"] = model
    for var in ("VLLM_PORT", "VLLM_HOST"):
        os.environ.pop(var, None)

logger = logging.getLogger(__name__)

# EMSR859_1 AOI (~21 km x 21 km, south-central Chile) and event window.
AOI_BBOX = [-72.73, -37.41, -72.59, -37.22]
WINDOW_START, WINDOW_END = "2026-01-17", "2026-01-18"

QUERY = f"""\
Wildfire event EMSR859_1 (Copernicus EMS activation), south-central Chile.
Study area bbox [west, south, east, north] = {AOI_BBOX}; event window {WINDOW_START} to {WINDOW_END}.

Scientific question: which combination of satellite sensors best constrains (a) the ignition
time and (b) the final burned area of this fire, and what experiment would discriminate between
these competing hypotheses:
  H-timing:  geostationary imagers (MTG FCI / MSG SEVIRI) detect the fire before polar-orbiting
             thermal sensors (VIIRS, Sentinel-3 SLSTR, MODIS), versus the reverse;
  H-extent:  Sentinel-2 dNBR maps the final burned area more accurately than Sentinel-1 SAR
             backscatter/coherence change, versus SAR being more reliable under persistent smoke.
Produce a justified, testable workflow that uses only data this system can access, and say
explicitly where the evidence is insufficient."""


async def _run(out_path: Path, rounds: int | None, sequential: bool, execute: bool = False) -> None:
    from agenticeoecosystem.agents.virtual_lab.config import VirtualLabConfig
    from agenticeoecosystem.agents.virtual_lab.runner import run_virtual_lab

    overrides = {}
    if rounds is not None:
        overrides["max_rounds"] = rounds
    if execute:
        overrides["mode"] = "execute"
    if sequential:
        overrides["parallel"] = False
    config = VirtualLabConfig.from_env(**overrides)
    logger.info("Model: %s via EVE_ENDPOINT (provider %s)", config.model,
                os.environ["MULTI_AGENT_PROVIDER"])
    logger.info("Virtual Lab config: %s", config.model_dump(mode="json", exclude={"allowed_tools"}))
    logger.info("Query:\n%s", QUERY)

    result: dict = {"case": "EMSR859_1", "aoi_bbox": AOI_BBOX, "query": QUERY,
                    "config": config.model_dump(mode="json")}
    try:
        answer, record, ledger, agents = await run_virtual_lab(QUERY, config)
        result.update(final_answer=answer, agents_called=agents,
                      lab_record=record.model_dump(mode="json") if record else None,
                      ledger=ledger.to_dict())
    except Exception as e:
        logger.exception("Virtual Lab run failed")
        result["error"] = repr(e)

    out_path.write_text(json.dumps(result, indent=2, default=str))
    logger.info("Result written to %s", out_path)
    if result.get("final_answer"):
        logger.info("\n%s\n%s\n%s", "=" * 80, result["final_answer"], "=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=None, help="Deliberation rounds (default: config).")
    parser.add_argument("--sequential", action="store_true", help="Run specialists one at a time.")
    parser.add_argument("--execute", action="store_true",
                        help="After the plan, run the lab's fixed analyses (Sentinel Hub on CDSE) "
                             "and conclude from the results.")
    parser.add_argument("--model", default=EVE_MODEL, help=f"Model served at EVE_ENDPOINT (default: {EVE_MODEL}).")
    args = parser.parse_args()
    force_eve(args.model)

    setup_logging(log_file="virtual_lab_emsr859")
    logs_dir = Path.cwd() / "logs"
    logs_dir.mkdir(exist_ok=True)
    out_path = logs_dir / f"virtual_lab_emsr859_result_{datetime.now():%Y%m%d_%H%M%S}.json"
    asyncio.run(_run(out_path, args.rounds, args.sequential, args.execute))


if __name__ == "__main__":
    main()
