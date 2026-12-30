#!/bin/bash
# In an isolated DTK directory containing the original tools/idle.sh and acceptance/.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p verify
hy-smi -d "$DEVICE" |tee -a verify/status.log |awk -v d="$DEVICE" '$1==d&&$6=="0%"&&$7+0==0{ok=1} END{exit !ok}'
libs=()
for f in src/*.cu;do libs+=("./$(basename "$f" .cu).so");done
python3 -B acceptance/check_outputs.py "${libs[@]}" >verify/standard.log
python3 -B tools/check_runs.py "${libs[@]}" >verify/runs.log
wc -l verify/*.log
