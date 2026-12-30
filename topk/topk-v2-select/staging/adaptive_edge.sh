#!/bin/bash
# From topk-v2-select/ with a balanced run directory as argument.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
cp cross/tools/probe_edge.py staging/adaptive_edge.sh "$1/tools/"
cd "$1"
source tools/idle.sh
mkdir edge
sha256sum -c --quiet bal/build.sha
sed 's/"bn1", "f01", "f02", "f03", "bn4"/"bs3", "g07", "g08", "g12", "g13", "g14"/' tools/probe_edge.py >tools/edge.py
cp tools/edge.py edge/
sha256sum tools/{edge.py,probe_edge.py,check_outputs.py,idle.sh,adaptive_edge.sh} >edge/files.sha
hy-smi -d 6|tee edge/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/edge.py >edge/measure.log
echo OK >edge/exit.log
