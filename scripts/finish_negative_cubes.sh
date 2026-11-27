#!/usr/bin/env bash
# Detached follow-up of build_negative_cubes.sh: wait for a running build (PID $1, optional) to exit, then run the
# controls one cube at a time (EUMETSAT Data Tailor allows only 3 queued+running jobs per account), two passes so
# rejected SEVIRI requests are retried. eventcube resumes: files already on disk are skipped.
#   setsid nohup bash scripts/finish_negative_cubes.sh <pid> > output/eventcube/negatives_finish.log 2>&1 &
cd "$(dirname "$0")/.."
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
for pass in 1 2; do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  JOBS=1 bash scripts/build_negative_cubes.sh
done
echo "=== finished $(date -u +%FT%TZ)"
