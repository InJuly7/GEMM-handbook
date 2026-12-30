#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c empty/build.sha
mkdir grid
cp staging/src/g37.cu src/
cp staging/grid/{run.sh,grid.cu} grid/
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/g37.cu -o g37.so >grid/kernel.build 2>&1 &
pid=$!
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC grid/grid.cu -o sweep >grid/host.build 2>&1
wait "$pid"
sha256sum src/g37.cu grid/{grid.cu,run.sh} g37.so sweep >grid/build.sha
ln -sfn sweep bench
TIMED_PHASE=0 MODES="P W C H D J" ROUNDS=24 bash tools/test.sh time grid/full b{856,144,432,216,360,288}.cu
TIMED_PHASE=2 MODES="P W" ROUNDS=24 bash tools/test.sh time grid/repair b{856,144,432,216,360,288}.cu 2>grid/phase.log
TIMED_PHASE=0 MODES="W P" ROUNDS=24 bash tools/test.sh time grid/retest b{360,288,432,856,216,144}.cu
ln -sfn original bench
echo OK >grid/exit.log
