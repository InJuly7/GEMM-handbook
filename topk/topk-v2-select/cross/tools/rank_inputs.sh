#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir rank
sha256sum tools/{rank_inputs.sh,rank_inputs.py,check_outputs.py,idle.sh} >rank/files.sha
hy-smi -d 6 | tee rank/status.log | awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/rank_inputs.py >rank/run.log 2>&1
echo OK >rank/exit.log
