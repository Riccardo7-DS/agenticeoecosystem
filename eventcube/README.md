# eventcube

Rebuilds a Copernicus EMS wildfire event from its ImpactMesh ID as a set of co-registered GeoTIFFs across
Sentinel-1, Sentinel-2, Sentinel-3 and MSG/MTG. Standalone: it imports nothing from `src/agenticeoecosystem`.

```bash
# from agenticeoecosystem/
uv run python -m eventcube EMSR527_6                              # everything
uv run python -m eventcube EMSR527_6 --satellites S2,S3           # subset: S1, S2, S3, GEO (aliases MSG, MTG)
uv run python -m eventcube EMSR527_6 --stage plan                 # tables only, no pixels
uv run python -m eventcube EMSR527_6 --stage check                # re-run the self-check on what is on disk
uv run python -m eventcube EMSR527_6 --geo-step 1                 # hourly geostationary slots (default 12 h)
uv run python -m eventcube EMSR527_6 --start 2021-08-03T00:00 --end 2021-08-20T00:00   # override the window
```

Re-running skips files already written, so an interrupted run resumes.

Requires ImpactMesh-Fire in `data/ImpactMesh-Fire/data/`; it is not in git. See *Data: ImpactMesh-Fire* in the
main README for the download steps.

## What it does

1. **ImpactMesh**: finds the sub-event's tiles in `data/ImpactMesh-Fire/data/`, takes the UTM zone, the AOI (union
   of tiles, 10 m) and the event timestamps from them.
2. **CEMS**: activation metadata from the Copernicus EMS API. Window = the CEMS event onset or the activation time,
   whichever is earlier, to the latest ImpactMesh event-step acquisition, plus 1 h on both sides (`WINDOW_BUFFER`:
   sources stamp the same pass minutes apart). `--start` / `--end` are taken as given.
3. **Availability**: Sentinel Hub catalogue (S1 GRD, S2 L2A, S3 OLCI, S3 SLSTR) grouped into overpasses; EUMETSAT
   Data Store slots for MTG FCI if it exists and sees the AOI, else MSG SEVIRI (0 deg, then IODC).
4. **Overpasses**: historical TLEs from Space-Track (`gp_history`) propagated with SGP4 for every satellite in
   `orbits.SATELLITES`, joined to what was actually acquired.
5. **Fetch**: each acquisition is written on one of two grids in the AOI's UTM zone.
6. **Render**: one PNG per raster and `grid.png` (sensors x days).
7. **Check**: cross-checks the tables and rasters and writes `checks.json`; the exit code is 1 if a check fails.

## Output: `output/eventcube/<event>/`

| Path | Content |
|---|---|
| `rasters/*.tif` | float32 cloud-optimised GeoTIFFs, NaN = no data, band names and units in the tags |
| `manifest.parquet`, `manifest.csv` | one row per raster: name fields, bounds, pixel size, bands, units, orbit, valid fraction, sun zenith, source product IDs |
| `event.json` | event metadata, window, AOI and region bounds, and the settings of the run |
| `checks.json` | `passed`, and per check its status (`ok`, `warn`, `fail`, `skipped`) and the problems found |
| `availability.csv` | every acquisition found, per sensor |
| `overpasses.csv` | every predicted pass, with the products acquired on it |
| `grid.png`, `quicklooks/` | display only; stretches are not baked into the rasters |
| `empty.json` | acquisitions that had no valid pixel on the grid (not retried) |
| `cache/` | TLEs and geostationary lat/lon crops |

File name: `{eventID}_{subeventID}_{satellite}_{instrument}_{product}_{timestamp}_{grid}_{UTMzone}.tif`,
e.g. `EMSR527_6_S3A_SLSTR_BT37_20210804T090552_region_34N.tif`. `writer.parse_name()` reverses it.

| Grid | Extent | Products (pixel size) |
|---|---|---|
| `aoi` | union of the ImpactMesh tiles | S2 `MSI/RGB`, S1 `SAR/VVVH`, ImpactMesh `MSI/IML2A`, `SAR/IMRTC`, `EMS/BURNMASK`, `COPDEM/ELEVATION` (all 10 m, pixel-aligned) |
| `region` | 150 km square centred on the AOI | `OLCI/RGB` (300 m), `SLSTR/BT37` (1 km), `SEVIRI/IR039`, `SEVIRI/NATCOL` (3 km), `FCI/IR038` (2 km), `FCI/NATCOL` (1 km) |

Units: S2 and OLCI reflectance (0-1); S1 `VVVH` linear gamma0, terrain corrected; `BT37` = SLSTR S7 and F1 in K;
SEVIRI/FCI `IR03x` in K and `NATCOL` = NIR1.6, VIS0.8, VIS0.6 TOA reflectance in %, not sun-angle corrected.
ImpactMesh products keep ImpactMesh's own units (S2 reflectance x 10000, S1 dB).

## Checks

| Check | Level | Fails or warns when |
|---|---|---|
| `event_step_fetched` | fail | the pass ImpactMesh labels as the event step has no S2 `RGB` / S1 `VVVH` raster within 30 min |
| `fetch_complete` | fail | an acquisition of `availability.csv` is neither on disk nor in `empty.json` |
| `groups_present` | fail | a requested satellite group has no raster (e.g. no geostationary coverage of the AOI) |
| `onset_in_window` | fail | the CEMS onset is outside the window (skipped if CEMS lists none) |
| `orbits_plausible` | fail | a satellite in service has no TLEs, or TLEs of the wrong kind of orbit (wrong NORAD ID) |
| `acquisitions_predicted` | fail | a catalogued acquisition has no predicted pass of that satellite |
| `idle_satellites` | warn | a requested Sentinel was predicted overhead but acquired nothing |
| `rasters_filled` | warn | a raster has under 5 % valid pixels |

## Extending

- Another band set or sensor on CDSE: add a `Product` row in `config.py` and list it in `fetchers/__init__.py`.
- Another source: subclass `fetchers.base.Fetcher` (`search` and `fetch`).
- Another satellite in the overpass table: add a row to `orbits.SATELLITES` (NORAD ID, reach, launch date and, if
  retired, last day of operations).

Credentials are read from `.env`: `CDSE_CLIENT_ID/SECRET`, `EUMETSAT_CONSUMER_KEY/SECRET`,
`SPACETRACK_USER/PASSWORD` (the last only for `overpasses.csv`).
