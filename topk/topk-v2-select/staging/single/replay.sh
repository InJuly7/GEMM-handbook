#!/bin/bash
# Run from topk-v2-select after the tail replay.
set -eo pipefail
d=$1
test -e "$d/tail/profile.log"
mkdir -p "$d/staging/"{src,single}
cp staging/src/cq{0,1,3,5}.cu "$d/staging/src/"
cp staging/single/{run.sh,profile.sh,isa.sh,reuse.py,metadata.py,boundary.sh,boundary.py} "$d/staging/single/"
cd "$d"
bash staging/single/run.sh
bash staging/single/isa.sh
bash staging/single/profile.sh
bash staging/single/boundary.sh
