#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c early/build.sha
mkdir finish
cp staging/src/{ct0,ct1,ct4,ct5,cu0,cu2,cu3}.cu src/
for n in ct0 ct1 ct4 ct5 cu0 cu2 cu3;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >finish/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cn0,ct0,ct1,ct4,ct5,cu0,cu2,cu3}.cu {cq1,cn0,ct0,ct1,ct4,ct5,cu0,cu2,cu3}.so original timed tail/{edge,solo} staging/finish/{run.sh,decode.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >finish/build.sha
test "$(cat early/risk.log)" = OK
for t in decode check_outputs;do
 hy-smi -d 6|tee -a finish/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/finish/decode.py >finish/decode.log
 else
 python3 -B tools/$t.py ./{cq1,cn0,ct0,ct1,ct4,ct5,cu0,cu2,cu3}.so >finish/$t.log
 fi
done
ln -sfn timed bench
root=$PWD
trap 'cd "$root";ln -sfn original bench' EXIT
MODES="C H I" ROUNDS=24 bash tools/test.sh time finish/ct src/{cq1,ct0,ct1,ct4,ct5,cn0}.cu
MODES="H C I" ROUNDS=24 bash tools/test.sh time finish/cu src/{cq1,cu0,cu2,cu3,cn0,ct1}.cu
cd finish
for n in cq1 cn0 ct0 ct1 ct4 ct5 cu0 cu2 cu3;do ln -s ../$n.so .;done
for m in a b c d e f g h B;do ln -s ../tail/input-$m.bin .;done
ln -s ../tail/edge bench
MODES="e f g a c" ROUNDS=24 bash ../tools/test.sh time te ../src/{cq1,ct0,ct1,ct4,ct5,cn0}.cu
MODES="g f e c a" ROUNDS=24 bash ../tools/test.sh time ue ../src/{cq1,cu0,cu2,cu3,cn0,ct1}.cu
echo OK >exit.log
