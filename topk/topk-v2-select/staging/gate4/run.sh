#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat generic/profile.log)" = OK
sha256sum --quiet -c generic/build.sha
sha256sum --quiet -c pair/build.sha
mkdir gate4
sha256sum --quiet -c wave/build.sha
cp staging/src/{g28,g29}.cu src/
cp staging/gate4/run.sh gate4/
for n in g28 g29;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >gate4/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/aefhlmuvwx/eflmpqtz/' -e 's/"bs3", "ca5", "g20", "bv0"/"cc3", "g26", "g28", "g29"/' wide/align.py >gate4/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cc3,g26,g28,g29}.cu {cc3,g26,g28,g29}.so standard custom solo original input-{a,b,e,f,l,m,p,q,r,t,w,x,y,z}.bin gate4/{align.py,run.sh} >gate4/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a gate4/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B gate4/align.py >gate4/align.log
  else
    python3 -B tools/$t.py ./{cc3,g26,g28,g29}.so >gate4/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J L F Z" ROUNDS=24 bash tools/test.sh time gate4/standard src/{cc3,g26,g28,g29}.cu
ln -sfn custom bench
MODES="a b e f l m p q r t w x y z" ROUNDS=24 bash tools/test.sh time gate4/mixed src/{cc3,g26,g28,g29}.cu
ln -sfn original bench
echo OK >gate4/exit.log
