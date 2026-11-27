#!/usr/bin/env bash
# Fire-free control cubes: for each positive cube, the same AOI with the window and trigger shifted back
# OFFSET_DAYS (default 60), S2 + S3 + GEO only, the geostationary step/first slot copied from the positive's
# event.json "run". Output: output/eventcube/<event>NEG<OFFSET_DAYS>/, log next to it in build.log.
# Re-running skips files already written (eventcube resumes).
#   bash scripts/build_negative_cubes.sh                      # the default 10 controls (9 single-AOI events + EMSR836_1; EMSR859_1 has no geostationary coverage)
#   OFFSET_DAYS=90 JOBS=2 bash scripts/build_negative_cubes.sh EMSR527_6 EMSR859_1
cd "$(dirname "$0")/.."
OFFSET_DAYS=${OFFSET_DAYS:-60}
JOBS=${JOBS:-3}
EVENTS=${*:-"EMSR527_6 EMSR674_1 EMSR676_1 EMSR677_1 EMSR686_1 EMSR832_1 EMSR833_1 EMSR834_1 EMSR835_1 EMSR836_1"}
export OFFSET_DAYS

build_one() {  # $1 = positive event
  local run step slot out
  run=$(python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['run']; print(r.get('geo_step_h', 12), r.get('geo_first_slot_h', 6))" \
        "output/eventcube/$1/event.json") || { echo "FAILED $1 (no positive event.json)"; return; }
  read -r step slot <<< "$run"
  out="output/eventcube/${1}NEG${OFFSET_DAYS}"
  mkdir -p "$out"
  uv run python -m eventcube "$1" --negative-days "$OFFSET_DAYS" --satellites S2,S3,GEO \
    --geo-step "$step" --geo-first-slot "$slot" > "$out/build.log" 2>&1
  echo "$( [ $? -eq 0 ] && echo done || echo 'FAILED/CHECKS' ) ${1}NEG${OFFSET_DAYS} (geo step ${step} h)"
}
export -f build_one

printf '%s\n' $EVENTS | xargs -P "$JOBS" -I{} bash -c 'build_one {}'
