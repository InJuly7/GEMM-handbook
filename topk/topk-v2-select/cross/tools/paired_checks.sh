#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir paired_checks
sha256sum tools/{paired_checks.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >paired_checks/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/bd2.cu |tee paired_checks/standalone.log
sha256sum tools/window.py >paired_checks/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a paired_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./bd2.so |tee "paired_checks/$script.log"
done
