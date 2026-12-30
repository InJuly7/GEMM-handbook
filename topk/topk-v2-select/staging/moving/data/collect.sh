#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum original tail/solo cq1.so cw4.so cw5.so cv4.so cx0.so cx1.so cx2.so cx3.so cx4.so cx5.so staging/moving/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >moving/config.sha
checkcard(){
 hy-smi -d 6|tee -a moving/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
for m in C H I e f g a c;do
  name=original
  if [[ "$m" == [a-z] ]];then name=tail/solo;fi
  d="$PWD/moving/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 781
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >moving/profile.log
