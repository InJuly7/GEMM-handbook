#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test "$(cat finish/profile.log)" = OK
sha256sum --quiet -c finish/build.sha
sha256sum staging/finish/risk.{py,sh} >finish/risk.sha
hy-smi -d 6|tee finish/risk.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/finish/risk.py >finish/risk.jsonl
echo OK >finish/risk.log
