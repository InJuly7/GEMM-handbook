#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c empty/build.sha
sha256sum --quiet -c ahead/build.sha
mkdir tail
cp staging/src/{ck3,ck5}.cu src/
cp staging/tail/{run.sh,build.py} tail/
for n in ck3 ck5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >tail/$n.build 2>&1 &
  pids+=("$!")
done
python3 -B tail/build.py >tail/records.txt
for n in edge solo;do
 hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC tail/$n.cu -o tail/$n >tail/$n.build 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{bs3,cc3,ci0,ck3,ck5,g24}.cu {bs3,cc3,ci0,ck3,ck5,g24}.so original timed driver.cu empty/timed.cu tail/{build.py,run.sh,edge.cu,solo.cu,edge,solo} tail/input-*.bin >tail/build.sha
for t in window check_outputs;do
 hy-smi -d 6|tee -a tail/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 python3 -B tools/$t.py ./{bs3,cc3,ci0,ck3,ck5,g24}.so >tail/$t.log
done
ln -sfn timed bench
MODES="C H D J P W L Z F" ROUNDS=24 bash tools/test.sh time tail/standard src/{bs3,cc3,ci0,ck3,ck5,g24}.cu
MODES="H C" ROUNDS=36 bash tools/test.sh time tail/retest src/{ck3,ci0,g24,cc3,bs3,ck5}.cu
ln -sfn original bench
cd tail
for n in bs3 cc3 ci0 ck3 ck5 g24;do ln -s ../$n.so .;done
ln -s edge bench
ln -s input-a.bin input-B.bin
MODES="a b c d e f g h" ROUNDS=24 bash ../tools/test.sh time edges ../src/{bs3,cc3,ci0,ck3,ck5,g24}.cu
echo OK >exit.log
