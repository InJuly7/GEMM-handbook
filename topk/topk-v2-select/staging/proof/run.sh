#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c finish/build.sha
mkdir proof
cp staging/src/{cv0,cv1,cv3,cv4}.cu src/
for n in cv0 cv1 cv3 cv4;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >proof/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cu0,cv0,cv1,cv3,cv4}.cu {cq1,cu0,cv0,cv1,cv3,cv4}.so original timed tail/{edge,solo} staging/proof/{run.sh,decode.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >proof/build.sha
test "$(cat finish/risk.log)" = OK
for t in decode check_outputs window;do
 hy-smi -d 6|tee -a proof/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/proof/decode.py >proof/decode.log
 else
 python3 -B tools/$t.py ./{cq1,cu0,cv0,cv1,cv3,cv4}.so >proof/$t.log
 fi
done
ln -sfn timed bench
root=$PWD
trap 'cd "$root";ln -sfn original bench' EXIT
MODES="C H I" ROUNDS=24 bash tools/test.sh time proof/main src/{cq1,cu0,cv0,cv1,cv3,cv4}.cu
MODES="I H C" ROUNDS=24 bash tools/test.sh time proof/retest src/{cv4,cv1,cq1,cv3,cu0,cv0}.cu
cd proof
for n in cq1 cu0 cv0 cv1 cv3 cv4;do ln -s ../$n.so .;done
for m in a b c d e f g h B;do ln -s ../tail/input-$m.bin .;done
ln -s ../tail/edge bench
MODES="e f g a c" ROUNDS=24 bash ../tools/test.sh time edges ../src/{cq1,cu0,cv0,cv1,cv3,cv4}.cu
echo OK >exit.log
