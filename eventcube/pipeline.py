"""The stages that build a reconstruction: plan (what exists) and fetch (write the rasters). quicklook.py renders it
and checks.py verifies it."""
import csv
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np

from .config import GEO_FIRST_SLOT_H, GEO_HOURS, GEO_STEP_H, GROUPS
from .fetchers import FETCHERS
from .fetchers.eumetsat import EumetsatFetcher
from .fetchers.impactmesh import ImpactMeshFetcher
from .orbits import historical_tles, overpasses
from .writer import build_manifest, file_name, raster_dir, write_raster

log = logging.getLogger("eventcube")
WORKERS = 4                                   # parallel slots/passes; Data Tailor and CDSE both tolerate this
MATCH_TOLERANCE = timedelta(minutes=10)       # a predicted overpass and a catalogued acquisition closer than this are the same pass


def _write_csv(path, rows):
    """Write a list of dicts as CSV (header from the union of keys, first-seen order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def search(event, groups=GROUPS, geo_step_h=GEO_STEP_H, window=None, geo_first_slot_h=GEO_FIRST_SLOT_H, geo_hours=GEO_HOURS):
    """Every acquisition available for the requested satellite groups (plus the labels) -> [(fetcher, acquisition)]."""
    start, end = window or event.window
    found = []
    for group in (*groups, *(("LABEL",) if event.has_labels else ())):     # controls have no ImpactMesh labels
        for fetcher in FETCHERS[group]:
            if isinstance(fetcher, ImpactMeshFetcher) and not event.has_labels:   # no ImpactMesh tiles for a control
                continue
            if isinstance(fetcher, EumetsatFetcher):
                fetcher = EumetsatFetcher(geo_step_h, geo_first_slot_h, geo_hours)
            acquisitions = fetcher.search(event, start, end)
            log.info("%s: %d acquisitions from %s", group, len(acquisitions), type(fetcher).__name__)
            if not acquisitions:
                log.warning("%s: nothing available for %s between %s and %s", group, event.key, start, end)
            found += [(fetcher, a) for a in acquisitions]
    return sorted(found, key=lambda pair: (pair[1].time, pair[1].product.instrument, pair[1].product.name))


def plan(event, found, window=None, run=None):
    """Write event.json (with the run settings), availability.csv (what each sensor acquired) and overpasses.csv
    (what flew over, from TLEs)."""
    start, end = window or event.window
    event.out_dir.mkdir(parents=True, exist_ok=True)
    (event.out_dir / "event.json").write_text(json.dumps(
        {**event.summary(), "window": [start.isoformat(), end.isoformat()], "run": run or {}}, indent=2))
    _write_csv(event.out_dir / "availability.csv", [
        {"file": file_name(event, a), "satellite": a.satellite, "instrument": a.product.instrument, "product": a.product.name,
         "time": a.time.isoformat(), "orbit": a.orbit, "grid": a.product.grid, "pixel_m": a.product.pixel_m,
         "n_source_products": len(a.source_ids)} for _, a in found])
    try:
        tles = historical_tles(start, end, event.out_dir / "cache" / "tles.json")
    except Exception as error:                 # no credentials / service down: the rasters do not depend on this table
        log.warning("overpasses.csv skipped: %s", error)
        return
    lon, lat = event.aoi.centre_lonlat
    passes = overpasses(lon, lat, start, end + MATCH_TOLERANCE, tles)    # the pass that ends the window peaks just after it
    for row in passes:
        matched = sorted({f"{a.product.instrument}/{a.product.name}" for _, a in found if a.satellite == row["satellite"]
                          and (row["kind"] == "geostationary" or abs(a.time - row["time"]) <= MATCH_TOLERANCE)})
        row["time"], row["acquired"] = row["time"].isoformat(), ";".join(matched)
    _write_csv(event.out_dir / "overpasses.csv", passes)
    log.info("overpasses.csv: %d passes of %d satellites", len(passes), len({r["satellite"] for r in passes}))


def fetch(event, found):
    """Download every acquisition not yet on disk and rebuild the manifest. Safe to interrupt and re-run."""
    empty_path = event.out_dir / "empty.json"                     # acquisitions that turned out to have no data on the grid
    empty = set(json.loads(empty_path.read_text())) if empty_path.exists() else set()
    todo = {}                                                     # one task per satellite pass / slot, products in sequence
    for fetcher, acquisition in found:
        name = file_name(event, acquisition)
        if name not in empty and not (raster_dir(event) / name).exists():
            todo.setdefault((acquisition.satellite, acquisition.time, type(fetcher)), []).append((fetcher, acquisition))
    log.info("fetch: %d files to write, %d already done", sum(map(len, todo.values())), len(found) - sum(map(len, todo.values())))

    def run(task):
        """Fetch and write the products of one pass; returns the names that had no valid pixel."""
        hollow = []
        for fetcher, acquisition in task:
            name = file_name(event, acquisition)
            try:
                pixels = fetcher.fetch(event, acquisition)
            except Exception as error:
                log.error("FAILED %s: %s", name, error)
                continue
            if np.isfinite(pixels).any():
                write_raster(event, acquisition, pixels)
                log.info("wrote %s (%.0f%% valid)", name, 100 * np.isfinite(pixels).mean())
            else:
                hollow.append(name)
                log.info("empty %s (pass does not cover the grid)", name)
        return hollow

    with ThreadPoolExecutor(WORKERS) as pool:
        for hollow in pool.map(run, todo.values()):
            empty.update(hollow)
            empty_path.write_text(json.dumps(sorted(empty)))
    manifest = build_manifest(event)
    log.info("manifest: %d files", len(manifest))
    return manifest
