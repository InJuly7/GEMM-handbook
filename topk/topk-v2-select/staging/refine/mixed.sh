#!/bin/bash
# Run in the refine directory after more.sh finishes.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test -f more/exit.log
sha256sum --quiet -c bal/build.sha
mkdir mixed
sha256sum mixed.sh mixed.py tools/{idle.sh,check_outputs.py} >mixed/files.sha
hy-smi -d 6|tee mixed/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B mixed.py >mixed/measure.log
echo OK >mixed/exit.log
