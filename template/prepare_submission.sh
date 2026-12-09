#!/usr/bin/env bash
# Build the submission image and save it as the file you upload:
#   ./prepare_submission.sh <team_name> <algorithm_name> <version>
# -> <team_name>_<algorithm_name>_<version>.tgz
set -euo pipefail
if [ $# -lt 3 ]; then
  echo "usage: $0 <team_name> <algorithm_name> <version>" >&2
  exit 2
fi
cd "$(dirname "$0")"
image="$1/$2:$3"
file="$1_$2_$3.tgz"
echo "building $image"
docker build -t "$image" .
size=$(docker image inspect -f '{{.Size}}' "$image")
echo "image size on disk: $(( size / 1000000 )) MB (limit 20000 MB)"
if [ "$size" -gt 20000000000 ]; then
  echo "WARNING: the image is over the 20 GB limit" >&2
fi
echo "saving $image to $file"
docker save "$image" | gzip > "$file"
ls -l "$file"
