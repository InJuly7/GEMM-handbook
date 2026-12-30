#!/bin/bash
# Run after hot/profile.sh, in the same independent workspace.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat hot/profile.log)" = OK
sha256sum --quiet -c hot/build.sha
mkdir wide
cp staging/src/{g20,ca5,bv0}.cu src/
cp staging/wide/run.sh wide/
for n in g20 ca5 bv0;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >wide/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/"bs3", "g18", "bz4", "g19"/"bs3", "ca5", "g20", "bv0"/' -e 's/\[0, 1\]/[0, 1, 2, 3]/' -e 's/% 8 == 4/% 16 == 4/' hot/align.py >wide/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{bs3,ca5,g20,bv0}.cu {bs3,ca5,g20,bv0}.so standard custom solo original input-{a,b,e,f,u,v,w,x}.bin wide/{align.py,run.sh} >wide/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a wide/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B wide/align.py >wide/align.log
  else
    python3 -B tools/$t.py ./{bs3,ca5,g20,bv0}.so >wide/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J L" ROUNDS=32 bash tools/test.sh time wide/standard src/{bs3,ca5,g20,bv0}.cu
ln -sfn custom bench
MODES="a b c d e f g u v w x l m" ROUNDS=24 bash tools/test.sh time wide/mixed src/{bs3,ca5,g20,bv0}.cu
ln -sfn standard bench
MODES="H C" ROUNDS=48 bash tools/test.sh time wide/retest src/{bv0,bs3,g20,ca5}.cu
ln -sfn original bench
echo OK >wide/exit.log
