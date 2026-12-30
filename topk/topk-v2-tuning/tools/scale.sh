#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
dir=$1
shift
mkdir -p "$dir"
python3 -B tools/scale.py >"$dir/host.cu"
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC "$dir/host.cu" -o "$dir/bench" >"$dir/host.build" 2>&1
libs=()
for lib; do libs+=("./$lib.so"); done
sha256sum tools/{balanced.py,sweep.py,scale.py,scale.sh} src/ay3.cu "$dir"/{host.cu,bench} "${libs[@]}" >"$dir/digests"
export SPACING=1
for order in forward reverse;do
  for WIDTH in 131072 262144 524288 819200; do
    for ROWS in 72 144 145 216 288 576 856;do
      hy-smi -d "$DEVICE" | tee -a "$dir/status.log" | awk -v d="$DEVICE" '$1==d && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
      export WIDTH ROWS
      echo "$order $WIDTH $ROWS"
      "$dir/bench" L "$((2*$#))" "${libs[@]}" >"$dir/$order-$WIDTH-$ROWS.log"
    done
  done
  libs=()
  for lib; do libs=("./$lib.so" "${libs[@]}");done
done
