#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p placement/{src,results,verify}
cp -r tools placement/
cp src/ck5.cu placement/src/
cp -r acceptance placement/
cp schedule/bench placement/
cp schedule/rotated/driver.sha256 placement/results/
cd placement
if [[ ${1:-} != time ]];then
 python3 -B tools/place_build.py
 for n in pad{1..4}; do
   hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared "$n.cu" -o "$n.so" >"$n.build" 2>&1 &
   pids+=("$!")
 done
 for pid in "${pids[@]}";do wait "$pid";done
 cp ../{ck5,cp5}.so .
 python3 -B tools/selector_elf.py ck5 cp5 pad1 pad2 pad3 pad4 >results/elf.txt
 sha256sum src/ck5.cu pad?.cu tools/{place_build.py,selector_elf.py,placement.sh} >results/source.sha256
 for n in ck5 cp5 pad{1..4};do cp "$n.so" "alt$n.so";done
 sha256sum *.so >results/libs.sha256
fi
if [[ ${1:-} == build ]];then exit 0;fi
sha256sum -c results/libs.sha256
names=(ck5 pad2 altcp5 altpad3 pad1 altpad4 altck5 cp5 pad4 altpad1 pad3 altpad2)
python3 -B tools/validate_batch.py placement ./pad?.so
MODES='F M P Q W C H D J X I Z' ROUNDS=48 bash tools/test.sh time results "${names[@]}"
