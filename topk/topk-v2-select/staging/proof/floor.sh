#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test "$(cat proof/risk.log)" = OK
sha256sum --quiet -c proof/build.sha
sha256sum staging/proof/floor.{py,sh} staging/proof/risk.py >proof/floor.sha
hy-smi -d 6|tee proof/floor.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/proof/floor.py >proof/floor.jsonl
echo OK >proof/floor.log
