#!/usr/bin/env bash
# 2026-11-08: rebuild the MSG cubes at 2 h, 08-18 UTC (rebuild_msg_daytime.sh), rerun
# E1 (all four scenarios) -> experiments/E1_v2 and single_sats -> experiments/single_sats_v2.
# Old results stay in experiments/E1 and experiments/single_sats (+ snapshots in experiments/archive/).
cd "$(dirname "$0")/.."
bash scripts/rebuild_msg_daytime.sh >> logs/rebuild_msg_daytime.log 2>&1   # resumes: files on disk are skipped
.venv/bin/python scripts/verify_msg_daytime.py || { echo "cube verification failed - reruns NOT started"; exit 1; }
for d in experiments/E1_v2 experiments/single_sats_v2; do [ -e "$d" ] && { echo "$d already exists - refusing to overwrite"; exit 1; }; done
echo "=== $(date '+%F %T') E1_v2"
JOBS=3 E1_OUT=experiments/E1_v2 bash experiments/E1/run_all.sh
echo "=== $(date '+%F %T') single_sats_v2"
uv run python scripts/run_modality_experiment.py --setups single_sats --events all --out experiments/single_sats_v2 --parallel 3
echo "=== $(date '+%F %T') all done"
