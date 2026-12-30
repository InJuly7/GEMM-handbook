#!/bin/bash
# Run from topk-v2-select/ under DTK on S3.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
d=$(mktemp -d "$PWD/stage-run-XXXXXXXX")
echo "$d"
mkdir -p "$d"/{src,tools,evidence}
cp cross/src/{ak2,bn1,bn4}.cu staging/src/bs*.cu "$d/src/"
cp tools/{idle.sh,check_outputs.py} cross/tools/{window.py,test.sh} sparse/tools/stamps.sh staging/run.sh "$d/tools/"
cd "$d"
names=(bn4 bs3 bn1 bs1 bs2)
libs=()
for n in "${names[@]}";do libs+=("./$n.so");done
for n in "${names[@]}";do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >evidence/$n.build 2>&1 &
 pids+=("$!")
done
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC src/ak2.cu -o bench >evidence/bench.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/*.cu tools/* bench *.so >evidence/build.sha
for t in window check_outputs;do
  hy-smi -d 6|tee -a evidence/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/$t.py "${libs[@]}" >"evidence/$t.log"
done
MODES="C H F J L" ROUNDS=21 bash tools/test.sh time evidence src/{bn4,bs3,bn1,bs1,bs2}.cu
for m in C H;do bash tools/stamps.sh "$m" "${names[@]}";done
mv stamps evidence/
echo OK >evidence/exit.log
