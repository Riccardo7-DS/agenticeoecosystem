"""Modality experiment, on the E1 `full` baseline (multi_agent_alert_e1.py, E0 P2, prompt v4) by
default, or with --pipeline steps on the older multi_agent_alert_steps.py.

Hypothesis: adding a new modality overcomes limitations in revisit time,
cloud cover and resolution. Each event is run with four sensor setups
(FIRE_ALERT_SENSORS); at most --parallel runs at a time.
Evaluation per run: final fused confidence and
TTA = t_last - t_activation + t_processing (hours).

Events without MSG data (MSG was succeeded by MTG FCI, e.g. EMSR837_8) use
FCI in its place: IR3.8 for SEVIRI IR3.9 and Natural Colour for MSG RGB.
A setup whose modalities are not all in the event window (e.g. no
geostationary data over the Americas) is not run; its result records why.

    uv run python scripts/run_modality_experiment.py
    uv run python scripts/run_modality_experiment.py --events EMSR527_6 --threshold 95 --out experiments/modality
    uv run python scripts/run_modality_experiment.py --events all --skip-existing --parallel 4   # E1 full
    uv run python scripts/run_modality_experiment.py --pipeline steps --events EMSR527_6 --out experiments/modality
    uv run python scripts/run_modality_experiment.py --table-only --events all --out experiments/modality
    uv run python scripts/run_modality_experiment.py --setups single_sats --events EMSR527_6 EMSR527_6NEG60
"""
import argparse
import asyncio
import csv
import json
import os
from datetime import datetime
from pathlib import Path

from agenticeoecosystem.experiment_events import EXPERIMENT_EVENTS, require_experiment_events

ROOT = Path(__file__).resolve().parents[1]
CUBES = ROOT / "output" / "eventcube"
AGENTS = ROOT / "src" / "agenticeoecosystem" / "agents"
# pipeline -> (script, result file it writes, extra env, default output dir)
PIPELINES = {
    "e1": (AGENTS / "multi_agent_alert_e1.py", "e1_result.json", {"FIRE_ALERT_E1_SCENARIO": "full"},
           ROOT / "experiments" / "modality_e1"),
    "steps": (AGENTS / "multi_agent_alert_steps.py", "fire_alert_steps_result.json", {},
              ROOT / "experiments" / "modality"),
}

# setup name -> composite keys (MSG flavour, FCI flavour)
SETUPS = {
    "msg_seviri":       (["msg_ir39"], ["fci_ir38"]),
    "msg_rgb":          (["msg_natcol"], ["fci_natcol"]),
    "slstr+msg_rgb":    (["slstr_f1", "slstr_s7", "msg_natcol"], ["slstr_f1", "slstr_s7", "fci_natcol"]),
    "s2+msg_seviri":    (["s2rgb", "msg_ir39"], ["s2rgb", "fci_ir38"]),
}
# single_sats experiment: one satellite/modality per run, with all of its composites
SINGLE_SATS = {
    "msg": (["msg_ir39", "msg_natcol"], ["fci_ir38", "fci_natcol"]),
    "s3":  (["olci", "slstr_f1", "slstr_s7"], ["olci", "slstr_f1", "slstr_s7"]),
    "s2":  (["s2rgb"], ["s2rgb"]),
}
# E4 (2026-11-11, on the 2-hourly MSG cubes): geostationary combined with Sentinel-3
E4 = {
    "geo_ir+slstr": (["msg_ir39", "slstr_f1", "slstr_s7"], ["fci_ir38", "slstr_f1", "slstr_s7"]),
    "geo+s3":       (["msg_ir39", "msg_natcol", "olci", "slstr_f1", "slstr_s7"],
                     ["fci_ir38", "fci_natcol", "olci", "slstr_f1", "slstr_s7"]),
}
# --setups name -> (setups, default output dir when --out is not given; None = the pipeline's default)
SETUP_SETS = {"modality": (SETUPS, None), "single_sats": (SINGLE_SATS, ROOT / "experiments" / "single_sats"),
              "e4": (E4, ROOT / "experiments" / "E4_v2")}


# (instrument, product) -> composite group a setup needs; SLSTR counts once for F1 and S7
GROUPS = {("SEVIRI", "IR039"): "msg_ir39", ("SEVIRI", "NATCOL"): "msg_natcol", ("FCI", "IR038"): "fci_ir38",
          ("FCI", "NATCOL"): "fci_natcol", ("SLSTR", "BT37"): "slstr", ("MSI", "RGB"): "s2rgb", ("OLCI", "RGB"): "olci"}


def all_events() -> list[str]:
    """The approved experiment eventcubes (agenticeoecosystem/experiment_events.py)."""
    return sorted(EXPERIMENT_EVENTS)


def window_groups(event: str) -> set[str]:
    """Composite groups with at least one quicklook inside the event window."""
    cube = CUBES / event
    start, end = (datetime.fromisoformat(t) for t in json.loads((cube / "event.json").read_text())["window"])
    with (cube / "manifest.csv").open(newline="") as fh:
        return {GROUPS[(r["instrument"], r["product"])] for r in csv.DictReader(fh)
                if (r["instrument"], r["product"]) in GROUPS and start <= datetime.fromisoformat(r["timestamp"]) <= end
                and (cube / "quicklooks" / (Path(r["file"]).stem + ".png")).exists()}


def plan_event(event: str, setups: dict = SETUPS) -> list[tuple[str, list[str] | None, str | None]]:
    """(setup, composite keys or None, skip reason or None) for every setup of an event."""
    groups = window_groups(event)
    flavour = 0 if {"msg_ir39", "msg_natcol"} & groups else 1
    plan = []
    for setup, keys in setups.items():
        needed = {"slstr" if k.startswith("slstr") else k for k in keys[flavour]}
        missing = sorted(needed - groups)
        plan.append((setup, keys[flavour], f"no data in event window for: {', '.join(missing)}" if missing else None))
    return plan


def is_done(path: Path) -> bool:
    """A result exists and the run did not end in an error (errored runs are redone by --skip-existing)."""
    return path.exists() and json.loads(path.read_text()).get("stop_reason") != "error"


async def run_one(pipeline: str, event: str, setup: str, sensors: list[str], threshold: str, out: Path,
                  limit: asyncio.Semaphore) -> None:
    """Run the pipeline once for an event and sensor setup; stdout/stderr go to run.out."""
    script, _, extra_env, _ = PIPELINES[pipeline]
    run_dir = out / event / setup
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **extra_env, "FIRE_ALERT_EVENT": event, "FIRE_ALERT_THRESHOLD_PCT": threshold,
           "FIRE_ALERT_SENSORS": ",".join(sensors), "FIRE_ALERT_LOG_DIR": str(run_dir)}
    async with limit:
        with (run_dir / "run.out").open("w") as fh:
            proc = await asyncio.create_subprocess_exec("uv", "run", "python", str(script), cwd=ROOT, env=env,
                                                        stdout=fh, stderr=asyncio.subprocess.STDOUT)
            code = await proc.wait()
    print(f"[{event} / {setup}] exit {code}", flush=True)


def write_skip(pipeline: str, event: str, setup: str, sensors: list[str], reason: str, out: Path) -> None:
    """Record a setup that cannot run on this event."""
    run_dir = out / event / setup
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / PIPELINES[pipeline][1]).write_text(json.dumps(
        {"event": event, "sensors": sensors, "stop_reason": "skipped", "skip_reason": reason}, indent=2))


async def run_grid(pipeline: str, events: list[str], threshold: str, out: Path, parallel: int,
                   skip_existing: bool, setups: dict) -> None:
    """Every runnable (event, setup), at most `parallel` at a time."""
    limit, jobs = asyncio.Semaphore(parallel), []
    for event in events:
        for setup, sensors, reason in plan_event(event, setups):
            if skip_existing and is_done(out / event / setup / PIPELINES[pipeline][1]):
                continue
            if reason:
                write_skip(pipeline, event, setup, sensors, reason, out)
            else:
                jobs.append(run_one(pipeline, event, setup, sensors, threshold, out, limit))
    print(f"{len(jobs)} runs to do", flush=True)
    await asyncio.gather(*jobs)


def build_table(pipeline: str, events: list[str], out: Path, setups: dict) -> None:
    """Collect every run's result file into results.csv and print it."""
    rows = []
    for event in events:
        for setup, sensors, _ in plan_event(event, setups):
            path = out / event / setup / PIPELINES[pipeline][1]
            r = json.loads(path.read_text()) if path.exists() else {}
            rows.append({"event": event, "setup": setup, "sensors": ",".join(r.get("sensors") or sensors),
                         "stop_reason": r.get("stop_reason", "missing (see run.out)"),
                         "skip_reason": r.get("skip_reason"), "steps": r.get("steps", r.get("images_inspected")),
                         "final_fused_confidence": r.get("final_fused_confidence", r.get("final_belief_pct")),
                         "t_activation": r.get("t_activation"), "t_last": r.get("t_last"),
                         "t_processing_h": r.get("t_processing_h"), "tta_h": r.get("tta_h"),
                         "belief_trajectory": " ".join(map(str, r.get("belief_trajectory") or []))})
    with (out / "results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{'event':<16} {'setup':<15} {'stop':<20} {'steps':>5} {'final%':>6} {'t_proc_h':>8} {'TTA_h':>8}")
    for r in rows:
        print(f"{r['event']:<16} {r['setup']:<15} {r['stop_reason']:<20} {str(r['steps']):>5} "
              f"{str(r['final_fused_confidence']):>6} {str(r['t_processing_h']):>8} {str(r['tta_h']):>8}")
    print(f"\nwritten: {out / 'results.csv'}")


def main() -> None:
    """Parse arguments, run the grid (unless --table-only) and build the results table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", nargs="+", default=["EMSR527_6", "EMSR760_1", "EMSR837_8"],
                        help="event folder names, or 'all' for every approved eventcube (experiment_events.py)")
    parser.add_argument("--exclude", nargs="*", default=[], help="events to leave out")
    parser.add_argument("--parallel", type=int, default=4, help="runs at a time")
    parser.add_argument("--skip-existing", action="store_true", help="skip runs that already have a result")
    parser.add_argument("--threshold", default="95", help="FIRE_ALERT_THRESHOLD_PCT for every run")
    parser.add_argument("--pipeline", choices=sorted(PIPELINES), default="e1",
                        help="e1 = E1 full baseline (default), steps = multi_agent_alert_steps.py")
    parser.add_argument("--out", type=Path, default=None, help="default: experiments/modality_e1 (e1), "
                        "experiments/modality (steps)")
    parser.add_argument("--setups", choices=sorted(SETUP_SETS), default="modality",
                        help="modality = the four setups above (default); single_sats = msg / s3 / s2 alone "
                        "(default out: experiments/single_sats)")
    parser.add_argument("--table-only", action="store_true", help="only rebuild results.csv from existing runs")
    args = parser.parse_args()
    setups, setups_out = SETUP_SETS[args.setups]
    out = args.out or setups_out or PIPELINES[args.pipeline][3]
    out = out if out.is_absolute() else ROOT / out
    events = [e for e in (all_events() if args.events == ["all"] else args.events) if e not in args.exclude]
    require_experiment_events(events)
    if not args.table_only:
        asyncio.run(run_grid(args.pipeline, events, args.threshold, out, args.parallel, args.skip_existing, setups))
    build_table(args.pipeline, events, out, setups)


if __name__ == "__main__":
    main()
