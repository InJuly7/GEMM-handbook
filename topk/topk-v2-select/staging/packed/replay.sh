#!/bin/bash
# Run from topk-v2-select on device 6. The first line is the work directory.
set -eo pipefail
log=$(mktemp)
trap 'rm -f "$log"' EXIT
bash staging/packed/run.sh |tee "$log"
d=$(head -n 1 "$log")
cp staging/packed/{align.py,profile.sh} "$d/"
cd "$d"
bash profile.sh
