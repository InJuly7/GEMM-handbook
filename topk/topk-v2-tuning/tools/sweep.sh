#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
dir=${1:-wide}
if [[ $dir == sweep ]];then dir=wide;fi
shift
mkdir -p "$dir"
python3 -B tools/sweep.py >"$dir/host.cu"
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC "$dir/host.cu" -o "$dir/bench" >"$dir/host.build" 2>&1
libs=()
for lib; do libs+=("./$lib.so"); done
sha256sum tools/{balanced.py,sweep.py,sweep.sh} src/ay3.cu "$dir"/{host.cu,bench} "${libs[@]}" >"$dir/digests"
for order in forward reverse;do
  for shape in 65536-0 131072-0 262144-0 262288-0 524288-0 819200-0 1048576-0 131072-16 524288-16 524288-32 524288-64 524288-128 524288-256 524288-1024; do
    hy-smi -d "$DEVICE" | tee -a "$dir/status.log" | awk -v d="$DEVICE" '$1==d && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
    export WIDTH=${shape%-*} SPACING=${shape#*-}
    mode=J
    if [[ $SPACING == 0 ]]; then mode=L; export SPACING=1;fi
    echo "$order $shape"
    "$dir/bench" "$mode" "$((4*$#))" "${libs[@]}" >"$dir/$order-$shape.log"
  done
  libs=()
  for lib; do libs=("./$lib.so" "${libs[@]}");done
done
