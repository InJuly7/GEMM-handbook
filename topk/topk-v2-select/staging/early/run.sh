#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c single/build.sha
sha256sum --quiet -c tail/build.sha
mkdir early
cp staging/src/cn{0,1,3,5}.cu src/
for n in cn0 cn1 cn3 cn5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >early/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cn0,cn1,cn3,cn5,ck5,ci0}.cu {cq1,cn0,cn1,cn3,cn5,ck5,ci0}.so original timed tail/{edge,solo} staging/early/{run.sh,decode.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >early/build.sha
for t in decode window check_outputs;do
 hy-smi -d 6|tee -a early/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/early/decode.py >early/decode.log
 else
 python3 -B tools/$t.py ./{cq1,cn0,cn1,cn3,cn5,ck5,ci0}.so >early/$t.log
 fi
done
ln -sfn timed bench
trap 'cd "$root";ln -sfn original bench' EXIT
root=$PWD
MODES="C H I D J P W" ROUNDS=24 bash tools/test.sh time early/main src/{cq1,cn0,cn1,cn3,cn5,ck5}.cu
MODES="I H C J D W P" ROUNDS=24 bash tools/test.sh time early/retest src/{ci0,cn3,cn5,cn0,cn1,cq1}.cu
cd early
for n in cq1 cn0 cn1 cn3 cn5 ck5 ci0;do ln -s ../$n.so .;done
for m in a b c d e f g h B;do ln -s ../tail/input-$m.bin .;done
ln -s ../tail/edge bench
MODES="a b c d e f g h" ROUNDS=24 bash ../tools/test.sh time edges ../src/{cq1,cn0,cn1,cn3,cn5,ck5}.cu
MODES="h g f e d c b a" ROUNDS=12 bash ../tools/test.sh time edge2 ../src/{ci0,cn3,cn5,cn0,cn1,cq1}.cu
echo OK >exit.log
