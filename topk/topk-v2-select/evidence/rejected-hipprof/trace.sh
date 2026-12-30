#!/bin/bash
# Run the short.cu driver and the libraries from the same chapter.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir trace
sha256sum bench tools/trace.sh ./q09.so ./r22.so ./s{02,09,16,29,40,59,60,63,66}.so >trace/files.sha
for mode in C I O R T; do
    hy-smi -d 6 | tee -a trace/status.log | awk '$1==6 && $6=="0%" && $7+0==0{ok=1} END{exit !ok}'
    if [[ $mode == C ]];then
        libs=(./q09.so ./s{02,09,16,29,60,66}.so)
    else
        libs=(./q09.so ./r22.so ./s{40,59,60,63,66}.so)
    fi
    hipprof --hip-trace --output-type 0 -o "$PWD/trace/$mode" "$PWD/bench" "$mode" 4 "${libs[@]}" >"trace/$mode.log" 2>&1
    gzip "trace/$mode.json"
done
