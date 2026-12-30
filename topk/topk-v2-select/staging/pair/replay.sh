#!/bin/bash
# Run from topk-v2-select, with the output directory from wide/replay.sh.
set -eo pipefail
d=$1
test -e "$d/wide/profile.log"
mkdir -p "$d/staging/"{src,pair}
cp staging/src/{g21,g22,g23}.cu "$d/staging/src/"
cp staging/pair/{run.sh,profile.sh,inputs.py} "$d/staging/pair/"
cd "$d"
bash staging/pair/run.sh
bash staging/pair/profile.sh
cp "$OLDPWD"/staging/pair/position.{py,sh} staging/pair/
bash staging/pair/position.sh
