#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir wave_checks
sha256sum tools/{wave_checks.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >wave_checks/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/{bn4,f01,f02,f03}.cu |tee wave_checks/standalone.log
sha256sum tools/window.py >wave_checks/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a wave_checks/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./{bn4,f01,f02,f03}.so |tee "wave_checks/$script.log"
done
