#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 ROUNDS=13
batch=$1
export MODES=$2
shift 2
files=()
for n; do files+=("src/$n.cu"); done
test -f src/ak2.cu
bash tools/test.sh build "$batch" "${files[@]}"
if [[ $1 != ak2 ]];then
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC src/ak2.cu -o bench >"$batch/driver.build" 2>&1
  sha256sum bench src/ak2.cu >>"$batch/env.log"
fi
sha256sum tools/{run.sh,check_outputs.py,audit_inputs.py,idle.sh} >>"$batch/env.log"
if [[ -n $AFTER ]]; then
  for i in {1..600};do if grep -qs 'HIP_PROF:finish' "$AFTER"; then break; fi;sleep 2;done
  grep -qs 'HIP_PROF:finish' "$AFTER"; sleep 2
fi
hy-smi -d 6 |tee -a "$batch/status.log"|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
python3 -B tools/check_outputs.py ./*.so |tee "$batch/independent.log"
bash tools/test.sh time "$batch" "${files[@]}"
bash tools/test.sh pmc "$batch" "${files[@]}"
