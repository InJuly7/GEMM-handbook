#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
sha256sum --quiet -c offset/build.sha
test "$(cat offset/exit.log)" = OK
python3 -B staging/offset/pitch.py
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC offset/pitch.cu -o offset/pitch >offset/pitch.build 2>&1
sha256sum offset/pitch{,.cu} empty/timed.cu staging/offset/pitch.{py,sh} >offset/pitch.sha
for n in g41 g42;do for i in 0 1 2;do ln -sfn "$n.so" "${n}p$i.so";done;done
ln -sfn offset/pitch bench
trap 'ln -sfn original bench' EXIT
TIMED_PHASE=0 MODES="a b c d e f g h" ROUNDS=24 bash tools/test.sh time offset/pitches src/{g41p0,g42p0,g41p1,g42p1,g41p2,g42p2}.cu
for m in a b g;do
 d="$PWD/offset/$m"
 mkdir "$d"
 hy-smi -d 6|tee -a offset/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 hipprof --pmc --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/bench" "$m" pmc ./{g41p0,g42p0,g41p1,g42p1,g41p2,g42p2}.so >"$d/pmc.log" 2>&1
 grep -q HIP_PROF:finish "$d/pmc.log"
 test -s "$d/metrics.csv"
done
echo OK >offset/done.log
