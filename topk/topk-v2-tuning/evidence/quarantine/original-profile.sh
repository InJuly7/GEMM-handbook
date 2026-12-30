#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
export PATH=/opt/dtk/rocprofiler/bin:$PATH
dir=$1
shift
mkdir -p "$dir"/{trace,waits,math}
idlecheck(){
    hy-smi -d "$DEVICE" |tee -a "$dir/status.log" |awk -v d="$DEVICE" '$1==d&&$6=="0%"&&$7+0==0{ok=1} END{exit !ok}'
}
libs=()
for name; do
    idlecheck
    libs+=("./$name.so")
    out=$PWD/$dir/trace/$name
    hipprof --hip-trace --output-type 0 -o "$out" "$PWD/bench" C 4 "./$name.so" >"$out.log" 2>&1
    gzip "$out.json"
done
for kind in waits math; do
    idlecheck
    counters="SQ_WAVES SQ_WAVE_CYCLES SQ_WAVE_READY SQ_WAIT_CNT_VM SQ_WAIT_CNT_LGKM SQ_WAIT_CNT_ANY SQ_WAIT_BARRIER SQ_INSTS_VMEM_WR"
    if [[ $kind == math ]];then
        counters="SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_BRANCH"
    fi
    d=$PWD/$dir/$kind
    printf 'pmc: %s\nkernel: topk_\n' "$counters" >"$d/input.txt"
    timeout 120 rocprof -i "$d/input.txt" -d "$d/tmp" -o "$d/out.csv" "$PWD/bench" C pmc "${libs[@]}" >"$d/run.log" 2>&1
done
MODES=C bash tools/test.sh pmc "$dir" "$@"
