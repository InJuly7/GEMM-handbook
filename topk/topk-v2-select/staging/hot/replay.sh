#!/bin/bash
# Run from topk-v2-select, with the output directory from packed/replay.sh.
set -eo pipefail
d=$1
test -e "$d/extra/exit.log"
mkdir -p "$d/staging/"{src,hot}
cp staging/src/{g18,g19}.cu "$d/staging/src/"
cp staging/hot/{run.sh,profile.sh,spread.py} "$d/staging/hot/"
cd "$d"
bash staging/hot/run.sh
bash staging/hot/profile.sh
