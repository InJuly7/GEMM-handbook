#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
sha256sum --quiet -c empty/build.sha
mkdir empty-first
mv empty/{timed.cu,timed.build,driver.py,t0,t1,t2,retest,phase*.log,build.sha,exit.log} timed empty-first/
cp staging/empty/driver.py empty/
python3 -B empty/driver.py
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC empty/timed.cu -o timed >empty/timed.build 2>&1
sha256sum src/{bs3,ci0,g35,g34,cc3,g36}.cu {bs3,ci0,g35,g34,cc3,g36}.so results/standard.cu original timed empty/{driver.py,timed.cu,run.sh} >empty/build.sha
ln -sfn timed bench
for phase in 0 1 2;do
 modes="P W"
 if [[ $phase == 0 ]];then modes="P W F Q C H D J";fi
 TIMED_PHASE=$phase MODES="$modes" ROUNDS=24 bash tools/test.sh time empty/t$phase src/{bs3,ci0,g35,g34,cc3,g36}.cu 2>empty/phase$phase.log
done
TIMED_PHASE=0 MODES="W P" ROUNDS=36 bash tools/test.sh time empty/retest src/{ci0,cc3,bs3,g36,g34,g35}.cu
ln -sfn original bench
echo OK >empty/exit.log
