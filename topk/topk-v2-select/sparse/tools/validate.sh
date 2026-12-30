#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
hy-smi -d 6 |tee evidence/verify-status.log |awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
sha256sum tools/{validate.sh,validate.py,check_outputs.py} >evidence/validate.sha
python3 -B tools/validate.py >evidence/validate.log
echo OK >evidence/verify-exit.log
