#!/bin/bash
# Collect wave cycles and elapsed cycles on the same dispatch, separately from KDA timing.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
export PATH=/opt/dtk/rocprofiler/bin:$PATH
dir=$PWD/sgpr-waves
mkdir -p "$dir"
libs=(./bl0.so ./bp0.so ./bp1.so ./bp2.so ./bo0.so ./bp3.so ./bp4.so ./bp5.so)
sha256sum bench tools/wave_counts.sh "${libs[@]}" >"$dir/manifest"
printf 'pmc: GRBM_COUNT SQ_WAVE_CYCLES SQ_WAVES SQ_WAIT_CNT_VM SQ_WAIT_BARRIER SQ_INSTS_VMEM_RD SQ_INSTS_VALU\nkernel: topk_\n' >"$dir/input.txt"
for mode in C F; do
  for order in forward reverse; do
    hy-smi -d "$DEVICE" |tee -a "$dir/status.log" |awk -v d="$DEVICE" '$1==d&&$6=="0%"&&$7+0==0{ok=1} END{exit !ok}'
    stem="$dir/$order-$mode"
    timeout 120 rocprof -i "$dir/input.txt" -d "$dir/tmp" -o "$stem.csv" "$PWD/bench" "$mode" pmc "${libs[@]}" >"$stem.log" 2>&1
    test "$(wc -l <"$stem.csv")" == 17
    test "$(grep -c '^ok ' "$stem.log")" == 8
    tmp=()
    for lib in "${libs[@]}"; do tmp=("$lib" "${tmp[@]}"); done
    libs=("${tmp[@]}")
  done
done
