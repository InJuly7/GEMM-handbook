#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir metadata
sha256sum tools/{metadata.py,metadata.sh,check_outputs.py} >metadata/scripts.sha
hy-smi -d 6|tee metadata/status.log |awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/metadata.py|tee metadata/metadata.log
