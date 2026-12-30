#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir fusion_checks
sha256sum tools/{fusion_checks.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >fusion_checks/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/{bh0,bj2,bn1,e01}.cu |tee fusion_checks/standalone.log
sha256sum tools/window.py >fusion_checks/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a fusion_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./{bh0,bj2,bn1,e01}.so |tee "fusion_checks/$script.log"
done
