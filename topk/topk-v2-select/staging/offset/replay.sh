#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/single/boundary.log"
python3 -B staging/offset/generate.py
mkdir -p "$d/staging/"{src,offset}
cp staging/src/g{38..42}.cu "$d/staging/src/"
cp staging/offset/{run.sh,check.py,pitch.sh,pitch.py,profile.sh} "$d/staging/offset/"
cd "$d"
bash staging/offset/run.sh
bash staging/offset/pitch.sh
bash staging/offset/profile.sh
