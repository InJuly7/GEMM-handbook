#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c single/build.sha
sha256sum --quiet -c single/boundary.sha
mkdir offset
cp staging/src/g{38..42}.cu src/
for n in g{38..42};do
  (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >offset/$n.build 2>&1
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S src/$n.cu -o offset/$n.s >>offset/$n.build 2>&1
  gzip -n offset/$n.s
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,g38,g39,g40,cq3,ck5,g41,g42}.cu {cq1,g38,g39,g40,cq3,ck5,g41,g42}.so offset/*.s.gz original timed single/boundary staging/offset/{run.sh,check.py} tools/check_outputs.py >offset/build.sha
hy-smi -d 6|tee offset/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/offset/check.py >offset/check.log
trap 'ln -sfn original bench' EXIT
ln -sfn single/boundary bench
TIMED_PHASE=0 MODES="a b c d e f" ROUNDS=24 bash tools/test.sh time offset/edges src/{cq1,g38,g39,g40,cq3,ck5}.cu
ln -sfn timed bench
TIMED_PHASE=0 MODES="P W Q F C H D J" ROUNDS=24 bash tools/test.sh time offset/main src/{cq1,g38,g39,g40,cq3,ck5}.cu
echo OK >offset/exit.log
