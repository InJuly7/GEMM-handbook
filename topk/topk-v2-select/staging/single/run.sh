#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c tail/build.sha
sha256sum --quiet -c empty/build.sha
mkdir single
cp staging/src/cq{0,1,3,5}.cu src/
for n in cq0 cq1 cq3 cq5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >single/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{ck5,cq0,cq1,cq3,cq5,ci0}.cu {ck5,cq0,cq1,cq3,cq5,ci0}.so original timed staging/single/{run.sh,reuse.py,metadata.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >single/build.sha
for t in window check_outputs reuse metadata;do
  hy-smi -d 6|tee -a single/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  case "$t" in
    reuse|metadata) PYTHONPATH=tools python3 -B staging/single/$t.py >single/$t.log;;
    *) python3 -B tools/$t.py ./{ck5,cq0,cq1,cq3,cq5,ci0}.so >single/$t.log;;
  esac
done
ln -sfn timed bench
trap 'ln -sfn original bench' EXIT
for phase in 0 1 2;do
 modes="P W"
 if [[ $phase == 0 ]];then modes="C H D J P W";fi
 TIMED_PHASE=$phase MODES="$modes" ROUNDS=24 bash tools/test.sh time single/t$phase src/{ck5,cq0,cq1,cq3,cq5,ci0}.cu 2>single/phase$phase.log
done
TIMED_PHASE=0 MODES="W P H C J D" ROUNDS=36 bash tools/test.sh time single/retest src/{cq5,ck5,ci0,cq1,cq0,cq3}.cu 2>single/retest.log
echo OK >single/exit.log
