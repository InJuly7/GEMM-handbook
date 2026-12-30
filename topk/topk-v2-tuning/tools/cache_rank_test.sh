#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p ranks
if [[ $1 == build ]];then
  for name in bj{0..4};do
    hipcc -std=c++20 --offload-arch=gfx938 -O3 -DINPUT_FILE="\"../src/$name.cu\"" tools/cache_rank_test.cu -o "ranks/$name" >"ranks/$name.build" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}";do wait "$p";done
  sha256sum src/bj?.cu tools/cache_rank_test.{cu,sh} ranks/bj? >ranks/manifest
else
  sha256sum -c ranks/manifest >ranks/digests.log
  for name in bj{0..4};do
    hy-smi -d "$DEVICE" |tee -a ranks/status.log|awk -v d="$DEVICE" '$1==d && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
    "ranks/$name"
  done >ranks/checks.log
fi
