#!/bin/sh
# Evaluation worker: send every image to the submission's API, check the answers'
# format and, when ground truth is mounted, score them.
#
#   /data/images  document images, sub-folders included (read-only)
#   /data/gt      ground truth in the competition layout (optional)
#   /work         answers/, timings.csv (per image), report.json
#
# SCORE=full (default; per-template report), public (overall rounded metrics
# only, as returned to teams), or none (format check only).
# ONLY_WITH_GT=1 sends only the images that have a ground-truth file.
set -u
API="${API:-http://api:8001}"
SCORE="${SCORE:-full}"
only=""
[ "${ONLY_WITH_GT:-0}" = "1" ] && only="--only-with-gt /data/gt"
status=0

kvrel evaluate --api "$API" --images /data/images --out /work/answers \
  --concurrency "${CONCURRENCY:-8}" --startup-timeout "${STARTUP_TIMEOUT:-600}" \
  --request-timeout "${REQUEST_TIMEOUT:-600}" --timings /work/timings.csv $only || status=1

echo "=== format check"
kvrel validate --pred /work/answers --input /data/images $only || status=1

if [ "$SCORE" != "none" ] && [ -d /data/gt ] && [ -n "$(ls -A /data/gt 2>/dev/null)" ]; then
  echo "=== score"
  if [ "$SCORE" = "public" ]; then
    kvrel score --gt /data/gt --pred /work/answers --public || status=1
  else
    kvrel score --gt /data/gt --pred /work/answers --out /work/report.json || status=1
  fi
fi
exit "$status"
