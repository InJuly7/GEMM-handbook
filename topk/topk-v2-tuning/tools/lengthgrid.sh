#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p lengthgrid
python3 -B tools/lengthgrid.py >lengthgrid/driver.cu
hipcc -std=c++20 -O3 --offload-arch=gfx938 lengthgrid/driver.cu -o lengthgrid/bench >lengthgrid/bench.build 2>&1
cp -r tools lengthgrid/
cd lengthgrid
names=(ci0 ck5 cq1 cn0 cn3 ct1 ct2 cu0 cu1 cu2)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum driver.cu bench *.so >manifest
MODES='a b c d e f g h i j k l m' ROUNDS=20 bash tools/test.sh time results "${names[@]}"
