#!/bin/bash
# Run from topk-v2-select, with the output directory from hot/replay.sh.
set -eo pipefail
d=$1
test -e "$d/hot/profile.log"
mkdir -p "$d/staging/"{src,wide}
cp staging/src/{g20,ca5,bv0}.cu "$d/staging/src/"
cp staging/wide/{run.sh,profile.sh} "$d/staging/wide/"
cd "$d"
bash staging/wide/run.sh
bash staging/wide/profile.sh
