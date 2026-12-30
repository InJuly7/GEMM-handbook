#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir sweep
sha256sum tools/{sweep.sh,votes.py,check_outputs.py,idle.sh} {ay3,d04,d06}.so >sweep/files.sha
sed 's/"ay3", "d01", "d03", "d04"/"ay3", "d04", "d06"/' tools/votes.py >sweep/driver.py
hy-smi -d 6 | tee sweep/status.log | awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH="$PWD/tools" python3 -B sweep/driver.py >sweep/measure.log 2>&1
echo OK >sweep/exit.log
