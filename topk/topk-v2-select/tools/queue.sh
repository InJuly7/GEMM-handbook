#!/bin/bash
set -eo pipefail
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 ROUNDS=13
dest=$1
shift
files=()
for n; do files+=("src/$n.cu"); done
bash tools/test.sh build "$dest" "${files[@]}"
if [[ -n $PROBE ]];then
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC tools/"$PROBE".cu -o bench >"$dest/probe.build" 2>&1
  sha256sum bench tools/"$PROBE".cu >>"$dest/env.log"
fi
hy-smi -d 6 |awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
python3 tools/check_outputs.py ./*.so |tee "$dest"/independent.log
bash tools/test.sh time "$dest" "${files[@]}"
bash tools/test.sh pmc "$dest" "${files[@]}"
