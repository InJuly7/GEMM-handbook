#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c proof/build.sha
mkdir widened
cp staging/src/{cw0,cw1,cw2,cw3,cw4,cw5}.cu src/
for n in cw0 cw1 cw2 cw3 cw4 cw5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >widened/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cu0,cv4,cw0,cw1,cw2,cw3,cw4,cw5}.cu {cq1,cu0,cv4,cw0,cw1,cw2,cw3,cw4,cw5}.so original timed tail/{edge,solo} staging/widened/{run.sh,decode.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >widened/build.sha
test "$(cat proof/risk.log)" = OK
for t in decode check_outputs;do
 hy-smi -d 6|tee -a widened/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/widened/decode.py >widened/decode.log
 else
 python3 -B tools/$t.py ./{cq1,cu0,cv4,cw0,cw1,cw2,cw3,cw4,cw5}.so >widened/$t.log
 fi
done
bash staging/widened/risk.sh
ln -sfn timed bench
root=$PWD
trap 'cd "$root";ln -sfn original bench' EXIT
MODES="C H I" ROUNDS=24 bash tools/test.sh time widened/second src/{cq1,cu0,cv4,cw3,cw4,cw5}.cu
MODES="I H C" ROUNDS=24 bash tools/test.sh time widened/first src/{cq1,cu0,cv4,cw0,cw1,cw2}.cu
cd widened
for n in cq1 cu0 cv4 cw0 cw1 cw2 cw3 cw4 cw5;do ln -s ../$n.so .;done
for m in a b c d e f g h B;do ln -s ../tail/input-$m.bin .;done
ln -s ../tail/edge bench
MODES="e f g a c" ROUNDS=24 bash ../tools/test.sh time e2 ../src/{cq1,cu0,cv4,cw3,cw4,cw5}.cu
MODES="a c e f g" ROUNDS=24 bash ../tools/test.sh time e1 ../src/{cq1,cu0,cv4,cw0,cw1,cw2}.cu
echo OK >exit.log
