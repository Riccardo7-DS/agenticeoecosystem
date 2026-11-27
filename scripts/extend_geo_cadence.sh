#!/usr/bin/env bash
# Densify the geostationary (MSG SEVIRI / MTG FCI) time series of the approved experiment cubes to one slot every
# GEO_STEP_H hours (default 2) between GEO_HOURS UTC (default 8-18: 08, 10, ..., 18; no night slots), in place: each cube is re-run with its own satellites and slot anchor from event.json,
# so availability.csv still lists S1/S2/S3, and eventcube skips files already on disk (the old 12 h / 4 h slots fall on
# the 2 h grid). Events come from src/agenticeoecosystem/experiment_events.py (26 positives + 9 NEG60 controls).
# SEVIRI cubes run one at a time (the EUMETSAT Data Tailor allows only 3 queued+running jobs per account); FCI cubes,
# which download chunks from the Data Store instead, run FCI_JOBS at a time alongside. Two passes retry rejected jobs.
# Log per cube: output/eventcube/<event>/geo_cadence.log; summary on stdout.
#   setsid nohup bash scripts/extend_geo_cadence.sh > output/eventcube/geo_cadence.log 2>&1 &
#   GEO_STEP_H=1 bash scripts/extend_geo_cadence.sh EMSR527_6 EMSR837_8      # subset / other cadence
cd "$(dirname "$0")/.."
export GEO_STEP_H=${GEO_STEP_H:-2} GEO_HOURS=${GEO_HOURS:-8-18}   # slots every GEO_STEP_H h, only from 08 to 18 UTC
FCI_JOBS=${FCI_JOBS:-3}
PASSES=${PASSES:-2}
EVENTS=${*:-$(uv run python -c "from agenticeoecosystem.experiment_events import EXPERIMENT_EVENTS as E; print(*E)")}
uv run python -c "import sys; from agenticeoecosystem.experiment_events import require_experiment_events as r; r(sys.argv[1:])" \
  $EVENTS || exit 1

extend_one() {  # $1 = cube folder name (positive, or <positive>NEG<days> control)
  local cube=$1 dir="output/eventcube/$1" args satellites slot
  read -r satellites slot <<< "$(python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['run']; \
print(','.join(r['satellites']), r.get('geo_first_slot_h', 6))" "$dir/event.json")" || { echo "FAILED $cube (no event.json)"; return; }
  if [[ $cube =~ ^(.+)NEG([0-9]+)$ ]]; then args=("${BASH_REMATCH[1]}" --negative-days "${BASH_REMATCH[2]}"); else args=("$cube"); fi
  uv run python -m eventcube "${args[@]}" --satellites "$satellites" --geo-step "$GEO_STEP_H" --geo-first-slot "$slot" --geo-hours "$GEO_HOURS" \
    > "$dir/geo_cadence.log" 2>&1
  local status=$?
  echo "$( [ $status -eq 0 ] && echo done || echo 'FAILED/CHECKS' ) $cube (geo step ${GEO_STEP_H} h, $(ls "$dir/rasters" | grep -cE '_(SEVIRI|FCI)_') geo rasters) $(date -u +%T)"
}
export -f extend_one

# SEVIRI vs FCI, from the instrument of the rasters already in each cube
read -r -a SEVIRI <<< "$(for e in $EVENTS; do ls "output/eventcube/$e/rasters" | grep -q _SEVIRI_ && echo "$e"; done | tr '\n' ' ')"
read -r -a FCI <<< "$(for e in $EVENTS; do ls "output/eventcube/$e/rasters" | grep -q _FCI_ && echo "$e"; done | tr '\n' ' ')"
echo "SEVIRI (sequential): ${SEVIRI[*]}"
echo "FCI (${FCI_JOBS} at a time): ${FCI[*]}"

for pass in $(seq "$PASSES"); do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  printf '%s\n' "${SEVIRI[@]}" | xargs -r -I{} bash -c 'extend_one {}' &
  printf '%s\n' "${FCI[@]}" | xargs -r -P "$FCI_JOBS" -I{} bash -c 'extend_one {}' &
  wait
done
echo "=== finished $(date -u +%FT%TZ)"
