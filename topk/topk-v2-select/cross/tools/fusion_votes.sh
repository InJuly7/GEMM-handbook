#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir fusion_votes
sha256sum tools/{fusion_votes.sh,votes.py,check_outputs.py,idle.sh} {ay3,bh0,bj2,bn1,e01}.so >fusion_votes/files.sha
sed 's/"ay3", "d01", "d03", "d04"/"ay3", "bh0", "bj2", "bn1", "e01"/' tools/votes.py >fusion_votes/driver.py
hy-smi -d 6 | tee fusion_votes/status.log | awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH="$PWD/tools" python3 -B fusion_votes/driver.py >fusion_votes/measure.log 2>&1
echo OK >fusion_votes/exit.log
