#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test -s widened/decode.log
sha256sum --quiet -c widened/build.sha
sha256sum staging/widened/risk.{py,sh} >widened/risk.sha
hy-smi -d 6|tee widened/risk.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/widened/risk.py >widened/risk.jsonl
echo OK >widened/risk.log
