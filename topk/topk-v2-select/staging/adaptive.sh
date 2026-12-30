#!/bin/bash
# Start in topk-v2-select under DTK with a free S3 card 6.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
d=$(mktemp -d "$PWD/adaptive-XXXXXXXX")
echo "$d"
mkdir -p "$d"/{src,tools,bal}
cp cross/src/ak2.cu staging/src/{bs3,g07,g08,g12,g13,g14}.cu "$d/src/"
cp tools/{idle.sh,check_outputs.py} cross/tools/{window.py,test.sh} staging/{balance.py,adaptive.sh} "$d/tools/"
cd "$d"
python3 -B tools/balance.py
cp balanced.cu bal/
for n in bs3 g07 g08 g12 g13 g14;do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >bal/$n.build 2>&1 &
 pids+=("$!")
done
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC balanced.cu -o bench >bal/bench.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
sha256sum balanced.cu src/*.cu tools/* bench *.so >bal/build.sha
for t in window check_outputs;do
  hy-smi -d 6|tee -a bal/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  python3 -B tools/$t.py ./{bs3,g07,g08,g12,g13,g14}.so >"bal/$t.log"
done
MODES="C H" ROUNDS=24 bash tools/test.sh time bal src/{bs3,g07,g08,g12,g13,g14}.cu
echo OK >bal/exit.log
