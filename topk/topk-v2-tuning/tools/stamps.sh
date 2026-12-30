#!/bin/bash
# Only HSA dispatch timestamps. Collect no counters during timing.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
export PATH=/opt/dtk/rocprofiler/bin:$PATH
mode=$1
shift
dest=$PWD/stamps/$mode
mkdir -p "$dest"
sha256sum "$(command -v rocprof)" tools/stamps.sh >"$dest/profiler.sha256"
for n in "$@";do
    hy-smi -d "$DEVICE" | tee -a "$dest/status.log" | awk -v d="$DEVICE" '$1==d && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
    mkdir -p "$dest/tmp"
    sha256sum bench "$n.so" >"$dest/$n.hash"
    rc=0
    timeout 120 rocprof --timestamp on -d "$dest/tmp" -o "$dest/$n.csv" "$PWD/bench" "$mode" 4 "./$n.so" >"$dest/$n.log" 2>&1 || rc=$?
    echo "$rc" >"$dest/$n.exit"
    test "$rc" -eq 0
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$dest/$n.log";then exit 2; fi
    test "$(grep -c '^stage ' "$dest/$n.log")" == 9
    test "$(wc -l <"$dest/$n.csv")" == 79
    head -1 "$dest/$n.csv" | grep -q 'BeginNs'
    echo "$mode $n ok"
done
