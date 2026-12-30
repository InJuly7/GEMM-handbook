#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir extra
sha256sum tools/{extra.sh,check_outputs.py,audit_inputs.py,frontier.py,reuse.py,standalone.sh} >extra/scripts.sha
WORK=$PWD/individual bash tools/standalone.sh src/b{37,38,39,40,41,42}.cu |tee extra/standalone.log
for script in audit_inputs frontier reuse;do
  hy-smi -d 6|tee -a extra/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/"$script".py ./b{37,38,39,40,41,42}.so |tee "extra/$script.log"
done
