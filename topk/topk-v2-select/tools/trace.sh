#!/bin/bash
# Collect timing packets only. No hardware counters or HIP API tracing.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir trace
sha256sum bench tools/trace.sh ./q09.so ./r22.so ./s{02,09,16,29,40,59,60,63,66}.so >trace/files.sha
sha256sum "$(command -v rocprof)" >trace/profiler.sha
for mode in C I O R T; do
    hy-smi -d 6 | tee -a trace/status.log | awk '$1==6 && $6=="0%" && $7+0==0{ok=1} END{exit !ok}'
    if [[ $mode == C ]];then
        libs=(./q09.so ./s{02,09,16,29,60,66}.so)
    else
        libs=(./q09.so ./r22.so ./s{40,59,60,63,66}.so)
    fi
    d=$PWD/trace
    rc=0
    rocprof --timestamp on -d "$d/raw-$mode" -o "$d/$mode.csv" "$PWD/bench" "$mode" 4 "${libs[@]}" >"$d/$mode.log" 2>&1 || rc=$?
    echo "$mode $rc" |tee -a "$d/exit.log"
    test "$rc" -eq 0
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$mode.log"; then exit 1; fi
    test "$(grep -c '^stage ' "$d/$mode.log")" -eq 63
    test "$(wc -l <"$d/$mode.csv")" -eq 547
    gzip "$d/$mode.csv"
done
