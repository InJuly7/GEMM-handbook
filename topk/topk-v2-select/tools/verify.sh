#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
mkdir -p audit
hipcc -O3 -std=c++20 --offload-arch=gfx938 tools/bounds.cu -o bounds >audit/bounds.build 2>&1
sha256sum tools/bounds.cu src/s11.cu bounds >audit/bounds.sha
idle() {
  hy-smi -d 6 |tee -a audit/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
}
idle
./bounds |tee audit/bounds.log
idle
python3 tools/check_outputs.py ./*.so |tee audit/independent.log
idle
python3 tools/audit_inputs.py ./*.so |tee audit/refined.log
idle
WORK=$PWD/audit/individual bash tools/standalone.sh src/*.cu |tee audit/standalone.log
sha256sum tools/{audit_inputs.py,check_outputs.py,standalone.sh,verify.sh,bounds.cu} >audit/scripts.sha
