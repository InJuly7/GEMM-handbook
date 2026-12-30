#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat generic/profile.log)" = OK
sha256sum --quiet -c generic/build.sha
sha256sum --quiet -c pair/build.sha
mkdir four
sha256sum --quiet -c wave/build.sha
cp staging/src/{g30,g31}.cu src/
cp staging/four/run.sh four/
for n in g30 g31;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >four/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/aefhlmuvwx/aefpqrst/' -e 's/"bs3", "ca5", "g20", "bv0"/"cc3", "g26", "g30", "g31"/' wide/align.py >four/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cc3,g26,g30,g31}.cu {cc3,g26,g30,g31}.so standard custom solo original input-{a,b,e,f,p,q,r,s,t,w,x}.bin four/{align.py,run.sh} >four/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a four/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B four/align.py >four/align.log
  else
    python3 -B tools/$t.py ./{cc3,g26,g30,g31}.so >four/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J Z" ROUNDS=24 bash tools/test.sh time four/standard src/{cc3,g26,g30,g31}.cu
ln -sfn custom bench
MODES="a b e f p q r s t w x" ROUNDS=24 bash tools/test.sh time four/mixed src/{cc3,g26,g30,g31}.cu
ln -sfn original bench
echo OK >four/exit.log
