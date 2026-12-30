#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 WIDTH=524288 SPACING=1024
mkdir evidence
d=evidence
idle_card(){
  hy-smi -d 6 | tee -a "$d/status.log" | awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
}
idle_card
hipcc --version >"$d/compiler.log"
for n in bg1 bq1 bq4; do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >"$d/$n.build" 2>&1 &
  pids+=("$!")
done
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC host.cu -o bench >"$d/host.build" 2>&1
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/*.cu tools/{measure,stamps,idle}.sh host.cu bench ./*.so >"$d/build.sha"
libs=(./bg1.so ./bq1.so ./bq4.so)
for order in forward reverse;do
  idle_card
  ./bench J 24 "${libs[@]}" >"$d/$order.log"
  libs=(./bq4.so ./bq1.so ./bg1.so)
done
bash tools/stamps.sh J bg1 bq1 bq4
mv stamps/J "$d/stamps"
echo OK >"$d/exit.log"
