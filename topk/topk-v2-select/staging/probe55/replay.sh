#!/bin/bash
# Run from topk-v2-select, with the output directory from gate4 replay.sh.
set -eo pipefail
d=$1
test -e "$d/gate4/profile.log"
mkdir -p "$d/staging/"{src,probe55}
cp staging/src/{g32,g33}.cu "$d/staging/src/"
cp staging/probe55/{run.sh,profile.sh} "$d/staging/probe55/"
cd "$d"
bash staging/probe55/run.sh
bash staging/probe55/profile.sh
