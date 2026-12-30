#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c widened/build.sha
mkdir moving
cp staging/src/{cx0,cx1,cx2,cx3,cx4,cx5}.cu src/
for n in cx0 cx1 cx2 cx3 cx4 cx5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >moving/$n.build 2>&1 &
  pids+=("$!")
done
python3 -B staging/moving/drivers.py
for n in standard edges;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC moving/$n.cu -o moving/$n >moving/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.cu {cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.so original tail/solo moving/{standard,edges,standard.cu,edges.cu} staging/moving/{run.sh,decode.py,drivers.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >moving/build.sha
test "$(cat widened/risk.log)" = OK
for t in decode check_outputs;do
 hy-smi -d 6|tee -a moving/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/moving/decode.py >moving/decode.log
 else
 python3 -B tools/$t.py ./{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.so >moving/$t.log
 fi
done
bash staging/moving/risk.sh
ln -sfn moving/standard bench
root=$PWD
trap 'cd "$root";ln -sfn original bench' EXIT
MODES="C H I" ROUNDS=20 bash tools/test.sh time moving/main src/{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.cu
MODES="H C" ROUNDS=20 bash tools/test.sh time moving/retest src/{cx1,cx4,cq1,cx3,cw5,cx5,cx0,cw4,cx2,cv4}.cu
cd moving
for n in cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5;do ln -s ../$n.so .;done
for m in a b c d e f g h B;do ln -s ../tail/input-$m.bin .;done
ln -s edges bench
MODES="a c e f g" ROUNDS=20 bash ../tools/test.sh time boundary ../src/{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.cu
echo OK >exit.log
