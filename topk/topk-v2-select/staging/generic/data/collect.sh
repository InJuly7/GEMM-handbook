#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum original solo standard bs3.so cc3.so ca5.so g24.so staging/generic/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >generic/config.sha
checkcard(){
 hy-smi -d 6|tee -a generic/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
for m in C H D J a b f m;do
  name=original
  if [[ "$m" == [a-z] ]];then name=solo;fi
  d="$PWD/generic/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{bs3,cc3,ca5,g24}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 313
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{bs3,cc3,ca5,g24}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >generic/profile.log
