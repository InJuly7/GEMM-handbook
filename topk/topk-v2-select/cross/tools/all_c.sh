#!/bin/bash
# Reuse the exact libraries already validated in each batch, changing only execution order.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir all_c
libs=(./q09.so ./s66.so ./u3.so ./ak2.so ./b{01..42}.so)
reverse=()
for lib in "${libs[@]}";do reverse=("$lib" "${reverse[@]}");done
sha256sum bench tools/all_c.sh tools/idle.sh "${libs[@]}" >all_c/files.sha
sha256sum "$(command -v rocprof)" >all_c/profiler.sha
d=$PWD/all_c
for order in forward reverse;do
    hy-smi -d 6 |tee -a all_c/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
    rc=0
    rocprof --timestamp on -d "$d/raw-$order" -o "$d/$order.csv" "$PWD/bench" C 4 "${libs[@]}" >"$d/$order.log" 2>&1 || rc=$?
    echo "$order $rc"|tee -a "$d/exit.log"
    test "$rc" = 0
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$order.log";then exit 1;fi
    test "$(grep -c '^stage ' "$d/$order.log")" -eq $((9*${#libs[@]}))
    test "$(wc -l <"$d/$order.csv")" -eq $((78*${#libs[@]}+1))
    gzip "$d/$order.csv"
    libs=("${reverse[@]}")
done
