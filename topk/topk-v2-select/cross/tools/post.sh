#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
hy-smi -d 6 |tee audit/post.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
sha256sum tools/{reuse.py,post.sh} > audit/post.sha
libs=()
for n;do libs+=("./$n.so");done
python3 -B tools/reuse.py "${libs[@]}" |tee audit/reuse.log
bash tools/trace.sh "$@"
