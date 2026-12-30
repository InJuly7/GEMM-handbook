#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
test -f results/exit.log
sha256sum --quiet -c results/build.sha
mkdir prof
sha256sum profile.sh bench *.so "$(command -v hipprof)" "$(command -v rocprof)" >prof/config.sha
for m in a b c d e f g;do
  d="$PWD/prof/$m"
  mkdir "$d"
  for task in stamp pmc;do
    hy-smi -d 6|tee -a prof/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
    echo "$task $m"
    if [[ $task == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/bench" "$m" 4 ./{bs3,g08,g12,g15,g16,g17}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 469
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/bench" "$m" pmc ./{bs3,g08,g12,g15,g16,g17}.so >"$d/pmc.log" 2>&1
      test -s "$d/metrics.csv"
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >prof/exit.log
