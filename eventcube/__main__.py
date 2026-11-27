"""Command line: python -m eventcube EMSR527_6 --satellites S1,S2,S3,MSG

Stages (default all): plan = metadata, availability and overpass tables; fetch = rasters and manifest; render = PNGs;
check = checks.json (exit code 1 if a check fails)."""
import argparse
import logging
from datetime import datetime

from dotenv import load_dotenv

from .config import ENV_FILE, GEO_FIRST_SLOT_H, GEO_HOURS, GEO_STEP_H, GROUP_ALIASES, GROUPS
from .event import Event, NegativeEvent

STAGES = ("plan", "fetch", "render", "check")


def _hour_range(text):
    """'8-18' -> (8, 18): first and last hour UTC of the geostationary slots kept."""
    first, last = (int(h) for h in text.split("-"))
    if not 0 <= first <= last <= 24:
        raise argparse.ArgumentTypeError(f"expected FIRST-LAST with 0 <= FIRST <= LAST <= 24, got {text!r}")
    return first, last


def main():
    """Parse the arguments and run the requested stages for one event."""
    parser = argparse.ArgumentParser(prog="eventcube", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("event", help="ImpactMesh sub-event ID, e.g. EMSR527_6")
    parser.add_argument("--satellites", default=",".join(GROUPS),
                        help="comma-separated: S1, S2, S3, GEO (MSG / MTG are aliases; the instrument is chosen by availability)")
    parser.add_argument("--stage", choices=STAGES, action="append", help="repeatable; default: all stages")
    parser.add_argument("--geo-step", type=float, default=GEO_STEP_H, help="hours between geostationary slots (0.25 = every scan)")
    parser.add_argument("--geo-first-slot", type=int, default=GEO_FIRST_SLOT_H, help="hour UTC the geostationary slots are anchored at")
    parser.add_argument("--geo-hours", type=_hour_range, default=GEO_HOURS, metavar="FIRST-LAST",
                        help="keep only geostationary slots between these hours UTC, inclusive (e.g. 8-18); default 0-24")
    parser.add_argument("--start", type=datetime.fromisoformat, help="override the window start (UTC, ISO 8601)")
    parser.add_argument("--end", type=datetime.fromisoformat, help="override the window end (UTC, ISO 8601)")
    parser.add_argument("--negative-days", type=int, metavar="N",
                        help="build a fire-free control <event>NEG<N> instead: the AOI of the already planned positive "
                             "cube <event>, its window and trigger shifted back by N days (no ImpactMesh/CEMS, no S1 labels)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    load_dotenv(ENV_FILE)
    from . import checks, pipeline, quicklook                      # imported after the environment is loaded

    event = NegativeEvent.of(args.event, args.negative_days) if args.negative_days else Event.parse(args.event)
    groups = tuple(dict.fromkeys(GROUP_ALIASES.get(g.strip().upper(), g.strip().upper()) for g in args.satellites.split(",")))
    unknown = set(groups) - set(GROUPS)
    if unknown:
        parser.error(f"unknown satellites {sorted(unknown)}; choose from {GROUPS} (or MSG / MTG)")
    window = (args.start or event.window[0], args.end or event.window[1])
    stages = args.stage or STAGES
    run = {"satellites": list(groups), "geo_step_h": args.geo_step, "geo_first_slot_h": args.geo_first_slot, "geo_hours": list(args.geo_hours), "start": str(args.start or ""), "end": str(args.end or "")}
    logging.getLogger("eventcube").info("%s: window %s -> %s, satellites %s", event.key, *window, groups)

    if "plan" in stages or "fetch" in stages:
        found = pipeline.search(event, groups, args.geo_step, window, args.geo_first_slot, args.geo_hours)
        if "plan" in stages:
            pipeline.plan(event, found, window, run)
        if "fetch" in stages:
            pipeline.fetch(event, found)
    if "render" in stages:
        print(quicklook.render(event, window))
    if "check" in stages and not checks.run(event, window, groups, run):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
