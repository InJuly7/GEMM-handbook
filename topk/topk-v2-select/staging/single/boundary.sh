#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c single/build.sha
python3 -B staging/single/boundary.py
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC single/boundary.cu -o single/boundary >single/boundary.build 2>&1
sha256sum single/boundary{,.cu} empty/timed.cu staging/single/boundary.{py,sh} >single/boundary.sha
test "$(cat single/profile.log)" = OK
ln -sfn single/boundary bench
trap 'ln -sfn original bench' EXIT
TIMED_PHASE=0 MODES="a b c d e f" ROUNDS=24 bash tools/test.sh time single/edges src/{ck5,cq0,cq1,cq3,cq5,ci0}.cu
echo OK >single/boundary.log
