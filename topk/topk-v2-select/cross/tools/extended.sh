#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir extended
sha256sum tools/{extended.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >extended/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/{av3,aw1,ay3,ay4,c01,c02,c03,c04,c05,c06,c07,c08,c09}.cu |tee extended/standalone.log
sha256sum tools/window.py >extended/window.sha
for script in audit_inputs frontier reuse window;do
  hy-smi -d 6|tee -a extended/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./{av3,aw1,ay3,ay4,c01,c02,c03,c04,c05,c06,c07,c08,c09}.so |tee "extended/$script.log"
done
