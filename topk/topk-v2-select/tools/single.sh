#!/bin/bash
# Preserve the same short.cu driver and launch sequence in isolated processes.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir single
sha256sum bench tools/single.sh ./q09.so ./s29.so ./s66.so >single/files.sha
sha256sum "$(command -v rocprof)" >single/profiler.sha
for order in forward reverse; do
    libs=(q09 s29 s66)
    if [[ $order == reverse ]];then libs=(s66 s29 q09);fi
    for n in "${libs[@]}";do
        hy-smi -d 6 |tee -a single/status.log|awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
        tag="$order-$n"
        d=$PWD/single
        rc=0
        rocprof --timestamp on -d "$d/raw-$tag" -o "$d/$tag.csv" "$PWD/bench" C 4 "./$n.so" >"$d/$tag.log" 2>&1 || rc=$?
        echo "$tag $rc" |tee -a "$d/exit.log"
        test "$rc" -eq 0
        if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$tag.log";then exit 1;fi
        test "$(grep -c '^stage ' "$d/$tag.log")" -eq 9
        test "$(wc -l <"$d/$tag.csv")" -eq 79
        gzip "$d/$tag.csv"
    done
done
