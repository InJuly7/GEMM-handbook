#!/bin/bash
# Run from topk-v2-select, with the output directory from wave replay.sh.
set -eo pipefail
d=$1
test -e "$d/wave/profile.log"
mkdir -p "$d/staging/"{src,four}
cp staging/src/{g30,g31}.cu "$d/staging/src/"
cp staging/four/{run.sh,profile.sh} "$d/staging/four/"
cd "$d"
bash staging/four/run.sh
bash staging/four/profile.sh
