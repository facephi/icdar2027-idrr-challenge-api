#!/usr/bin/env bash
# Build your API image and run the evaluation worker against it (no internet).
#   SAMPLES_IMAGES=... SAMPLES_GT=... [GPU_ID=0] [ONLY_WITH_GT=1] ./test_docker_image.sh
# The API runs without a GPU unless GPU_ID names one (docker-compose.gpu.yml).
# Images may sit in sub-folders (answers mirror them; names may repeat across folders).
# Results in WORKER_OUT (default ./worker_out): answers/ (one JSON per image),
# timings.csv (seconds per image; CONCURRENCY=1 for one image at a time), report.json.
set -euo pipefail
cd "$(dirname "$0")"
export WORKER_OUT="${WORKER_OUT:-./worker_out}"
mkdir -p "$WORKER_OUT"
rm -rf "$WORKER_OUT/answers" "$WORKER_OUT/report.json" "$WORKER_OUT/timings.csv"
export UID_GID="$(id -u):$(id -g)"

# The folders docker compose will mount (a missing folder is mounted empty)
export SAMPLES_IMAGES="${SAMPLES_IMAGES:-../samples/images}" SAMPLES_GT="${SAMPLES_GT:-../samples/gt}"
n=$( (find "$SAMPLES_IMAGES" -type f \( -iname '*.jpg' -o -iname '*.jpeg' \
        -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.tif' -o -iname '*.tiff' \
        -o -iname '*.webp' \) 2>/dev/null || true) | wc -l)
echo "images:       $SAMPLES_IMAGES ($n files)"
echo "ground truth: $SAMPLES_GT$([ -d "$SAMPLES_GT" ] || echo ' (missing: answers are not scored)')"
GPU_ID="${GPU_ID:-none}"
if [ "$GPU_ID" = none ]; then echo "GPU:          none (set GPU_ID=0 to give the API a GPU)"
else echo "GPU:          $GPU_ID"; fi
echo "results:      $WORKER_OUT"
[ "${ONLY_WITH_GT:-0}" = "1" ] && echo "only images with ground truth are sent"
[ "$n" -gt 0 ] || { echo "no images in $SAMPLES_IMAGES: set SAMPLES_IMAGES" >&2; exit 1; }
compose=(docker compose -f docker-compose.yml)
[ "$GPU_ID" = none ] || compose+=(-f docker-compose.gpu.yml)
status=0
"${compose[@]}" up --build --abort-on-container-exit --exit-code-from worker || status=$?
"${compose[@]}" down --remove-orphans > /dev/null 2>&1 || true
exit "$status"
