#!/bin/bash
set -eo pipefail
d=$1
mkdir -p "$d/staging/"{src,grid}
cp staging/src/g37.cu "$d/staging/src/"
cp staging/grid/{run.sh,grid.cu} "$d/staging/grid/"
cd "$d"
bash staging/grid/run.sh
