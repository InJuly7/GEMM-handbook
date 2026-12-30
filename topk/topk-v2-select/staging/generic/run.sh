#!/bin/bash
# Run after wide, with exclusive access to device 6.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat wide/profile.log)" = OK
sha256sum --quiet -c wide/build.sha
mkdir generic
cp staging/src/{cc3,g24}.cu src/
cp staging/generic/run.sh generic/
for n in cc3 g24;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >generic/$n.build 2>&1 &
  pids+=("$!")
done
sed -e 's/aefhlmuvwx/eflm/' -e 's/"bs3", "ca5", "g20", "bv0"/"bs3", "cc3", "ca5", "g24"/' wide/align.py >generic/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{bs3,cc3,ca5,g24}.cu {bs3,cc3,ca5,g24}.so standard custom solo original input-{a,b,e,f,l,m}.bin generic/{align.py,run.sh} >generic/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a generic/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B generic/align.py >generic/align.log
  else
    python3 -B tools/$t.py ./{bs3,cc3,ca5,g24}.so >generic/$t.log
  fi
done
ln -sfn standard bench
MODES="D J C H L F Z" ROUNDS=24 bash tools/test.sh time generic/standard src/{bs3,cc3,ca5,g24}.cu
ln -sfn custom bench
MODES="a b e f l m" ROUNDS=24 bash tools/test.sh time generic/mixed src/{bs3,cc3,ca5,g24}.cu
ln -sfn original bench
echo OK >generic/exit.log
