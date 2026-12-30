#!/bin/bash
# Run from topk-v2-select, with the output directory from wide/replay.sh.
set -eo pipefail
d=$1
test -e "$d/wide/profile.log"
mkdir -p "$d/staging/"{src,generic}
cp staging/src/{cc3,g24}.cu "$d/staging/src/"
cp staging/generic/{run.sh,profile.sh} "$d/staging/generic/"
cd "$d"
bash staging/generic/run.sh
bash staging/generic/profile.sh
