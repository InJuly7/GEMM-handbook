#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test -f more/exit.log
sha256sum --quiet -c bal/build.sha
mkdir repeat
sha256sum repeat.sh repeat.py tools/{idle.sh,check_outputs.py} >repeat/files.sha
hy-smi -d 6|tee repeat/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B repeat.py >repeat/measure.log
echo OK >repeat/exit.log
