#!/bin/bash
# Collect timing packets only. No hardware counters or HIP API tracing.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir trace
libs=()
for n;do libs+=("./$n.so");done
sha256sum bench tools/trace.sh "${libs[@]}" >trace/files.sha
sha256sum "$(command -v rocprof)" >trace/profiler.sha
for mode in C I X D J; do
    hy-smi -d 6 | tee -a trace/status.log | awk '$1==6 && $6=="0%" && $7+0==0{ok=1} END{exit !ok}'
    d=$PWD/trace
    rc=0
    rocprof --timestamp on -d "$d/raw-$mode" -o "$d/$mode.csv" "$PWD/bench" "$mode" 4 "${libs[@]}" >"$d/$mode.log" 2>&1 || rc=$?
    echo "$mode $rc" |tee -a "$d/exit.log"
    test "$rc" -eq 0
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$mode.log"; then exit 1; fi
    test "$(grep -c '^stage ' "$d/$mode.log")" -eq $((9*$#))
    test "$(wc -l <"$d/$mode.csv")" -eq $((78*$#+1))
    gzip "$d/$mode.csv"
done
