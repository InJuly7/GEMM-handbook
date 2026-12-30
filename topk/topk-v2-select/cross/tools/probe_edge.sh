#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir probe_edge
sha256sum tools/{probe_edge.sh,probe_edge.py,check_outputs.py,idle.sh} >probe_edge/files.sha
hy-smi -d 6 | tee probe_edge/status.log | awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/probe_edge.py >probe_edge/measure.log 2>&1
echo OK >probe_edge/exit.log
