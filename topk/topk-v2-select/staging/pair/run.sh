#!/bin/bash
# cwd is the independent work directory from wide/replay.sh
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat wide/profile.log)" = OK
sha256sum --quiet -c wide/build.sha
mkdir pair
cp staging/src/{g21,g22,g23}.cu src/
cp staging/pair/{run.sh,inputs.py} pair/
for n in g21 g22 g23;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >pair/$n.build 2>&1 &
  pids+=("$!")
done
(cd pair;for m in e a; do ln -s ../input-$m.bin .;done;python3 -B inputs.py)
for m in p q r s t y z;do ln -s pair/input-$m.bin .;done
sed -e 's/aefhlmuvwx/pqrstyz/' -e 's/"bs3", "ca5", "g20", "bv0"/"g20", "g21", "g22", "g23"/' -e 's/\[0, 1, 2, 3\]/[0, 1]/' wide/align.py >pair/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{g20,g21,g22,g23}.cu {g20,g21,g22,g23}.so standard custom solo original input-{a,b,e,f,p,q,r,s,t,y,z,w}.bin pair/{align.py,inputs.py,run.sh} >pair/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a pair/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B pair/align.py >pair/align.log
  else
    python3 -B tools/$t.py ./{g20,g21,g22,g23}.so >pair/$t.log
  fi
done
ln -sfn standard bench
MODES="C H" ROUNDS=32 bash tools/test.sh time pair/standard src/{g20,g21,g22,g23}.cu
ln -sfn custom bench
MODES="a b e f p q r s t y z w" ROUNDS=24 bash tools/test.sh time pair/mixed src/{g20,g21,g22,g23}.cu
ln -sfn original bench
echo OK >pair/exit.log
