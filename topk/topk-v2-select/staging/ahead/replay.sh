#!/bin/bash
# Run from topk-v2-select, with the output directory from generic/replay.sh.
set -eo pipefail
d=$1
test -e "$d/generic/profile.log"
mkdir -p "$d/staging/"{src,ahead}
cp staging/src/ci0.cu "$d/staging/src/"
cp staging/ahead/{run.sh,profile.sh,isa.sh} "$d/staging/ahead/"
cd "$d"
bash staging/ahead/run.sh
bash staging/ahead/profile.sh
bash staging/ahead/isa.sh
