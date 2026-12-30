#!/bin/bash
# Run from topk-v2-select, with the output directory from wave replay.sh.
set -eo pipefail
d=$1
test -e "$d/wave/profile.log"
mkdir -p "$d/staging/"{src,gate4}
cp staging/src/{g28,g29}.cu "$d/staging/src/"
cp staging/gate4/{run.sh,profile.sh} "$d/staging/gate4/"
cd "$d"
bash staging/gate4/run.sh
bash staging/gate4/profile.sh
