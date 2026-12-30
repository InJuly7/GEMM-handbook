#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c ahead/build.sha
sha256sum --quiet -c results/build.sha
mkdir empty
cp staging/src/{g34,g35,g36}.cu src/
cp staging/empty/{run.sh,driver.py} empty/
python3 -B empty/driver.py
for n in g34 g35 g36;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >empty/$n.build 2>&1 &
  pids+=("$!")
done
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC empty/timed.cu -o timed >empty/timed.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
libs=(bs3 ci0 g35 g34 cc3 g36)
sha256sum src/{bs3,ci0,g35,g34,cc3,g36}.cu {bs3,ci0,g35,g34,cc3,g36}.so results/standard.cu original timed empty/{driver.py,timed.cu,run.sh} >empty/build.sha
for t in window check_outputs;do
  hy-smi -d 6|tee -a empty/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/$t.py ./{bs3,ci0,g35,g34,cc3,g36}.so >empty/$t.log
done
ln -sfn timed bench
for phase in 0 1 2;do
 modes="P W"
 if [[ $phase == 0 ]];then modes="P W F Q C H D J";fi
 TIMED_PHASE=$phase MODES="$modes" ROUNDS=24 bash tools/test.sh time empty/t$phase src/{bs3,ci0,g35,g34,cc3,g36}.cu 2>empty/phase$phase.log
done
TIMED_PHASE=0 MODES="W P" ROUNDS=36 bash tools/test.sh time empty/retest src/{ci0,cc3,bs3,g36,g34,g35}.cu
ln -sfn original bench
echo OK >empty/exit.log
