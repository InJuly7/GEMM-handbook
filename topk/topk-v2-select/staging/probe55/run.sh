#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat generic/profile.log)" = OK
sha256sum --quiet -c generic/build.sha
sha256sum --quiet -c pair/build.sha
mkdir probe55
sha256sum --quiet -c gate4/build.sha
cp staging/src/{g32,g33}.cu src/
cp staging/probe55/run.sh probe55/
for n in g32 g33;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >probe55/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/aefhlmuvwx/aeflmpqrtw/' -e 's/"bs3", "ca5", "g20", "bv0"/"cc3", "g28", "g32", "g33"/' -e 's/\[0, 1, 2, 3\]/[0, 1]/' wide/align.py >probe55/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cc3,g28,g32,g33}.cu {cc3,g28,g32,g33}.so standard custom solo original input-{a,b,e,f,l,m,p,q,r,s,t,w,x}.bin probe55/{align.py,run.sh} >probe55/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a probe55/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B probe55/align.py >probe55/align.log
  else
    python3 -B tools/$t.py ./{cc3,g28,g32,g33}.so >probe55/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J L F Z" ROUNDS=24 bash tools/test.sh time probe55/standard src/{cc3,g28,g32,g33}.cu
ln -sfn custom bench
MODES="a b e f l m p q r s t w x" ROUNDS=24 bash tools/test.sh time probe55/mixed src/{cc3,g28,g32,g33}.cu
ln -sfn original bench
echo OK >probe55/exit.log
