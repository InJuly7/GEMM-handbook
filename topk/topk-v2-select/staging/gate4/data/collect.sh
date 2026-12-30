#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum original solo standard cc3.so g26.so g28.so g29.so staging/gate4/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >gate4/config.sha
checkcard(){
 hy-smi -d 6|tee -a gate4/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
for m in C H D J a t y z;do
  name=original
  if [[ "$m" == [a-z] ]];then name=solo;fi
  d="$PWD/gate4/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{cc3,g26,g28,g29}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 313
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{cc3,g26,g28,g29}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >gate4/profile.log
