#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
hy-smi -d 6|tee result/check-status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
sha256sum phase/{check.sh,check.py} tools/check_outputs.py >result/check.sha
PYTHONPATH=tools python3 -B phase/check.py >result/check.log
echo OK >result/check-exit.log
