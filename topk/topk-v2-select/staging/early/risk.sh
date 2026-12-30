#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test "$(cat early/profile.log)" = OK
sha256sum --quiet -c early/build.sha
sha256sum staging/early/risk.{py,sh} >early/risk.sha
hy-smi -d 6|tee early/risk.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/early/risk.py >early/risk.jsonl
echo OK >early/risk.log
