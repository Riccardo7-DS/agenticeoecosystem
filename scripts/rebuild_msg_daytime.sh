#!/usr/bin/env bash
# Rebuild the allowlisted MSG cubes with geostationary slots every 2 h from 08 to 18 UTC (2026-11-08).
# Off-grid geostationary rasters are moved to <cube>/rasters_offhours/ first. Run from agenticeoecosystem/.
set -u
PY=.venv/bin/python
GEO="--geo-step 2 --geo-first-slot 0 --geo-hours 8-18"
build() {  # build EVENT SATELLITES [extra args]
  local ev=$1 sats=$2; shift 2
  echo "=== $(date +%H:%M:%S) $ev"
  $PY -m eventcube "$ev" --satellites "$sats" $GEO "$@" || echo "!!! $ev exited $?"
}
for ev in EMSR527_6 EMSR674_1 EMSR676_1 EMSR677_1 EMSR686_1 EMSR760_1 \
          EMSR527_6NEG60 EMSR674_1NEG60 EMSR676_1NEG60 EMSR677_1NEG60; do
  $PY scripts/archive_offhours_geo.py --apply "$ev"
done
build EMSR527_6 S1,S2,S3,GEO
build EMSR674_1 S2,S3,GEO
build EMSR676_1 S2,S3,GEO
build EMSR677_1 S2,S3,GEO
build EMSR686_1 S1,S2,S3,GEO --start 2023-08-18T00:00:00 --end 2023-09-08T23:59:00
build EMSR760_1 S1,S2,S3,GEO
for ev in EMSR527_6 EMSR674_1 EMSR676_1 EMSR677_1; do build "$ev" S2,S3,GEO --negative-days 60; done
echo "=== $(date +%H:%M:%S) done"
