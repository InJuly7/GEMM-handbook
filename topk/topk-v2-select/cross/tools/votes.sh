#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir votes
sha256sum tools/{votes.sh,votes.py,check_outputs.py,idle.sh} {ay3,d01,d03,d04}.so >votes/files.sha
hy-smi -d 6 | tee votes/status.log | awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/votes.py >votes/measure.log 2>&1
echo OK >votes/exit.log
