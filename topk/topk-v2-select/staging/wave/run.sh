#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat generic/profile.log)" = OK
sha256sum --quiet -c generic/build.sha
sha256sum --quiet -c pair/build.sha
mkdir wave
cp staging/src/{g25,g26,g27}.cu src/
cp staging/wave/run.sh wave/
for n in g25 g26 g27;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >wave/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/aefhlmuvwx/aeflmpqrtw/' -e 's/"bs3", "ca5", "g20", "bv0"/"cc3", "g25", "g26", "g27"/' -e 's/\[0, 1, 2, 3\]/[0, 1]/' wide/align.py >wave/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cc3,g25,g26,g27}.cu {cc3,g25,g26,g27}.so standard custom solo original input-{a,b,e,f,l,m,p,q,r,t,w,x}.bin wave/{align.py,run.sh} >wave/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a wave/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B wave/align.py >wave/align.log
  else
    python3 -B tools/$t.py ./{cc3,g25,g26,g27}.so >wave/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J L F Z" ROUNDS=24 bash tools/test.sh time wave/standard src/{cc3,g25,g26,g27}.cu
ln -sfn custom bench
MODES="a b e f l m p q r t w x" ROUNDS=24 bash tools/test.sh time wave/mixed src/{cc3,g25,g26,g27}.cu
ln -sfn original bench
echo OK >wave/exit.log
