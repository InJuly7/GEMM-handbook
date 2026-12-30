#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir gate_checks
sha256sum tools/{gate_checks.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >gate_checks/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/bg1.cu |tee gate_checks/standalone.log
sha256sum tools/window.py >gate_checks/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a gate_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./bg1.so |tee "gate_checks/$script.log"
done
sha256sum tools/gate_inputs.py >gate_checks/gate_inputs.sha
hy-smi -d 6|tee -a gate_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
python3 -B tools/gate_inputs.py ./bg1.so ./bf2.so ./bd2.so ./ay3.so |tee gate_checks/gate_inputs.log
