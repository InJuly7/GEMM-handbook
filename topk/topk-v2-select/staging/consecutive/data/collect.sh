#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum original tail/solo cv4.so cx3.so cu0.so cw4.so cy0.so cy1.so cy2.so cy3.so cy4.so cy5.so staging/consecutive/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >consecutive/config.sha
checkcard(){
 hy-smi -d 6|tee -a consecutive/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
for m in I C H X Z;do
  name=original
  if [[ "$m" == [a-z] ]];then name=tail/solo;fi
  d="$PWD/consecutive/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 781
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >consecutive/profile.log
