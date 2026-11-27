"""Self-check of a cube: cross-checks the tables and rasters on disk against each other and writes checks.json.

Each check returns the list of problems it found (empty = ok) or None when its inputs are missing (skipped). A 'fail'
means the cube is not what was asked for; a 'warn' is worth a look but can be legitimate."""
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from .config import EVENT_TIMESTEP, PRODUCTS
from .event import Event
from .orbits import SATELLITES, historical_tles, orbit_anomalies
from .pipeline import MATCH_TOLERANCE

log = logging.getLogger("eventcube")
EVENT_STEP = {"S2L2A": "MSI/RGB", "S1RTC": "SAR/VVVH"}     # ImpactMesh modality -> fetched product that must contain its event step
EVENT_STEP_TOLERANCE = timedelta(minutes=30)               # ImpactMesh and the catalogue stamp one pass up to ~15 min apart
MIN_VALID_FRACTION = 0.05                                  # rasters with less valid area than this are reported
SENTINEL_GROUPS = ("S1", "S2", "S3")                       # groups whose satellite codes start with the group name


@dataclass
class Cube:
    """What the checks look at: the run settings and the tables of one event as they are on disk."""
    event: Event
    window: tuple[datetime, datetime]
    groups: tuple[str, ...]
    manifest: pd.DataFrame            # one row per raster, with a 'key' column (instrument/product)
    available: pd.DataFrame           # availability.csv, with a 'key' column
    passes: pd.DataFrame | None       # overpasses.csv; None if it was not written (no Space-Track access)
    empty: set[str]                   # acquisitions known to have no valid pixel

    @classmethod
    def load(cls, event, window, groups):
        """Read the tables of an event; fetch must have run."""
        out = event.out_dir
        manifest = pd.read_csv(out / "manifest.csv", parse_dates=["timestamp"])
        available = pd.read_csv(out / "availability.csv", parse_dates=["time"])
        for table in (manifest, available):
            table["key"] = table["instrument"] + "/" + table["product"]
        passes = pd.read_csv(out / "overpasses.csv", parse_dates=["time"]) if (out / "overpasses.csv").exists() else None
        empty = set(json.loads((out / "empty.json").read_text())) if (out / "empty.json").exists() else set()
        return cls(event, window, groups, manifest, available, passes, empty)

    @property
    def catalogued(self):
        """Acquisitions found in a catalogue (ImpactMesh's own samples excluded)."""
        own = [key for key, product in PRODUCTS.items() if product.collection in EVENT_STEP or product.group == "LABEL"]
        return self.available[~self.available["key"].isin(own)]


def event_step_fetched(cube):
    """The pass ImpactMesh labels as the event step was also fetched from the catalogue."""
    if not cube.event.has_labels:              # a NegativeEvent has no ImpactMesh event step
        return None
    problems = []
    for modality, key in EVENT_STEP.items():
        if PRODUCTS[key].group not in cube.groups:
            continue
        when, satellite = cube.event.times(modality)[EVENT_TIMESTEP], cube.event.platforms(modality)[EVENT_TIMESTEP]
        rows = cube.manifest[(cube.manifest["key"] == key) & (cube.manifest["satellite"] == satellite)]
        if not ((rows["timestamp"] - when).abs() <= EVENT_STEP_TOLERANCE).any():
            problems.append(f"no {key} raster of {satellite} within {EVENT_STEP_TOLERANCE} of the ImpactMesh event step {when}")
    return problems


def fetch_complete(cube):
    """Every acquisition of availability.csv is on disk or known to be empty (anything else failed to download)."""
    on_disk = set(cube.manifest["file"].str.removeprefix("rasters/"))
    return sorted(set(cube.available["file"]) - on_disk - cube.empty)


def groups_present(cube):
    """Every requested satellite group contributed at least one fetched raster."""
    fetched = set(cube.manifest["key"])
    return [f"{group}: no raster" for group in cube.groups
            if not fetched & {key for key, product in PRODUCTS.items() if product.group == group and product.collection not in EVENT_STEP}]


def onset_in_window(cube):
    """The window contains the event onset reported by CEMS."""
    onset, (start, end) = cube.event.onset_time, cube.window
    if onset is None:
        return None
    return [] if start <= onset <= end else [f"CEMS onset {onset} is outside the window {start} -> {end}"]


def orbits_plausible(cube):
    """Every satellite in service has element sets, and they describe the kind of orbit the database expects."""
    try:
        tles = historical_tles(*cube.window, cube.event.out_dir / "cache" / "tles.json")
    except Exception as error:
        log.warning("orbit check skipped: %s", error)
        return None
    return orbit_anomalies(tles, *cube.window)


def acquisitions_predicted(cube):
    """Every catalogued acquisition of a polar orbiter coincides with a predicted pass of that satellite."""
    if cube.passes is None:
        return None
    polar = {satellite.code for satellite in SATELLITES if satellite.reach_km}
    rows = cube.catalogued[cube.catalogued["satellite"].isin(polar)].drop_duplicates(["satellite", "time"])
    return [f"{row.satellite} {row.time}: acquired, but no predicted pass" for row in rows.itertuples()
            if not ((cube.passes.loc[cube.passes["satellite"] == row.satellite, "time"] - row.time).abs() <= MATCH_TOLERANCE).any()]


def idle_satellites(cube):
    """Requested Sentinels that were predicted overhead but acquired nothing (retired, commissioning or a wrong ID)."""
    if cube.passes is None:
        return None
    predicted = cube.passes[cube.passes["satellite"].str[:2].isin(set(cube.groups) & set(SENTINEL_GROUPS))]["satellite"].value_counts()
    return [f"{satellite}: {count} predicted passes, nothing acquired" for satellite, count in predicted.sort_index().items()
            if satellite not in set(cube.catalogued["satellite"])]


def rasters_filled(cube):
    """No raster is almost entirely no-data (a pass that only clips the grid)."""
    low = cube.manifest[cube.manifest["valid_fraction"] < MIN_VALID_FRACTION]
    return [f"{row.file}: {100 * row.valid_fraction:.2f}% valid" for row in low.itertuples()]


CHECKS = (("fail", event_step_fetched), ("fail", fetch_complete), ("fail", groups_present), ("fail", onset_in_window),
          ("fail", orbits_plausible), ("fail", acquisitions_predicted), ("warn", idle_satellites), ("warn", rasters_filled))


def run(event, window, groups, settings=None):
    """Run every check, write <out_dir>/checks.json and log the outcome; returns True if nothing failed."""
    cube, results = Cube.load(event, window, groups), {}
    for severity, check in CHECKS:
        problems = check(cube)
        status = "skipped" if problems is None else severity if problems else "ok"
        results[check.__name__] = {"status": status, "question": check.__doc__, "problems": problems or []}
        log.log(logging.INFO if status in ("ok", "skipped") else logging.WARNING, "check %-22s %s%s", check.__name__, status,
                "".join(f"\n    {p}" for p in problems or []))
    passed = all(result["status"] != "fail" for result in results.values())
    (event.out_dir / "checks.json").write_text(json.dumps(
        {"event": event.key, "passed": passed, "window": [t.isoformat() for t in window], "run": settings or {}, "checks": results}, indent=2))
    return passed
