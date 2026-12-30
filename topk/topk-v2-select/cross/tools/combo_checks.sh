#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir combo_checks
sha256sum tools/{combo_checks.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >combo_checks/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/d{01..05}.cu |tee combo_checks/standalone.log
sha256sum tools/window.py >combo_checks/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a combo_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./d{01..05}.so |tee "combo_checks/$script.log"
done
