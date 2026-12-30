#!/bin/bash
# Run from topk-v2-select, with the output directory from generic and pair replay.sh.
set -eo pipefail
d=$1
test -e "$d/generic/profile.log"
mkdir -p "$d/staging/"{src,wave}
cp staging/src/{g25,g26,g27}.cu "$d/staging/src/"
cp staging/wave/{run.sh,profile.sh} "$d/staging/wave/"
cd "$d"
bash staging/wave/run.sh
bash staging/wave/profile.sh
