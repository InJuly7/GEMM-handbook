#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum original single/boundary cq1.so g38.so g39.so g40.so cq3.so ck5.so staging/offset/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >offset/kda/config.sha
checkcard(){
 hy-smi -d 6|tee -a offset/kda/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
for m in P W a d e;do
  name=original
  if [[ "$m" == [a-z] ]];then name=single/boundary;fi
  d="$PWD/offset/kda/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp && "$m" == [a-z] ]];then continue;fi
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{cq1,g38,g39,g40,cq3,ck5}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 469
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{cq1,g38,g39,g40,cq3,ck5}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >offset/kda/profile.log
