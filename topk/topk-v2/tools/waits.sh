#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
libs=(./p*.so ./q*.so ./z*.so ./r00.so ./r22.so)
mkdir -p waits
sha256sum "$(command -v rocprof)" bench "${libs[@]}" >waits/env.log
for kind in waits math;do
  hy-smi -d 6 |tee -a waits/status.log |awk '$1==6 && $6=="0%" && $7+0==0{ok=1} END{exit !ok}'
  counters="SQ_WAVES SQ_WAVE_CYCLES SQ_WAVE_READY SQ_WAIT_CNT_VM SQ_WAIT_CNT_LGKM SQ_WAIT_CNT_ANY SQ_WAIT_BARRIER SQ_INSTS_VMEM_WR"
  if [[ $kind == math ]];then
    counters="SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_BRANCH"
  fi
  d="$PWD/waits/$kind"
  mkdir -p "$d"
  printf 'pmc: %s\nkernel: topk_\n' "$counters" >"$d/input.txt"
  timeout 90 rocprof -i "$d/input.txt" -d "$d/tmp" -o "$d/out.csv" "$PWD/bench" C pmc "${libs[@]}" >"$d/run.log" 2>&1
  wc -l "$d/out.csv"
done
