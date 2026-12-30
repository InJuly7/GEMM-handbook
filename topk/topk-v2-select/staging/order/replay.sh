#!/bin/bash
# From topk-v2-select on S3 device 6.
set -eo pipefail
log=$(mktemp)
bash staging/order/run.sh |tee "$log"
d=$(head -n 1 "$log")
test -f "$d/results/exit.log"
cp staging/order/{profile.sh,instrument.py,instrument.sh,replicate.sh} "$d/"
cd "$d"
bash profile.sh
bash instrument.sh
bash replicate.sh
