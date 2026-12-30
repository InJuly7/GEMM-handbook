#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test -s moving/profile.log
sha256sum --quiet -c moving/build.sha
sha256sum staging/moving/clamp.{py,sh} >moving/clamp.sha
hy-smi -d 6|tee moving/clamp.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/moving/clamp.py >moving/clamp.txt
echo OK >moving/clamp.log
