#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test "$(cat proof/profile.log)" = OK
sha256sum --quiet -c proof/build.sha
sha256sum staging/proof/risk.{py,sh} >proof/risk.sha
hy-smi -d 6|tee proof/risk.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/proof/risk.py >proof/risk.jsonl
echo OK >proof/risk.log
