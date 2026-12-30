#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
test -f results/exit.log
sha256sum --quiet -c results/build.sha
mkdir extra
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC driver.cu -o solo >extra/solo.build 2>&1
sha256sum original solo standard *.so profile.sh align.py "$(command -v rocprof)" "$(command -v hipprof)" >extra/config.sha
ln -sfn standard bench
MODES="H C" ROUNDS=48 bash tools/test.sh time extra/retest src/{bz2,bz4,bs3,g12}.cu
checkcard(){
 hy-smi -d 6|tee -a extra/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
checkcard
PYTHONPATH=tools python3 -B align.py >extra/align.log
for m in C H a b e f l m;do
  name=original
  if [[ "$m" != C && "$m" != H ]];then name=solo;fi
  d="$PWD/extra/$m"
  mkdir "$d"
  for task in stamp pmc;do
    checkcard
    echo "$task $m"
    if [[ "$task" == stamp ]];then
      rocprof --timestamp on -d "$d/raw" -o "$d/trace.csv" "$PWD/$name" "$m" 4 ./{bs3,bz4,g12,bz2}.so >"$d/stamp.log" 2>&1
      test "$(wc -l <"$d/trace.csv")" == 313
      gzip "$d/trace.csv"
    else
      hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/$name" "$m" pmc ./{bs3,bz4,g12,bz2}.so >"$d/pmc.log" 2>&1
      grep -q 'HIP_PROF:finish' "$d/pmc.log"
    fi
    if grep -iE 'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:' "$d/$task.log";then exit 2;fi
  done
done
echo OK >extra/exit.log
