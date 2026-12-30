#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 WIDTH=524288 SPACING=1024
mkdir result
sed -e 's/i%spacing==0/i%spacing==atoi(getenv("PHASE"))/' -e '/printf("sweep width/i\  printf("phase %d\\n",atoi(getenv("PHASE")));' host.cu >phase.cu
for n in bq4 bt0;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >result/$n.build 2>&1 &
  pids+=("$!")
done
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC phase.cu -o bench >result/bench.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
cp phase.cu result/
sha256sum phase/build.sh host.cu phase.cu tools/{idle,stamps}.sh src/{bq4,bt0}.cu bench {bq4,bt0}.so >result/build.sha
libs=(./bq4.so ./bt0.so)
for order in forward reverse;do
  for PHASE in 0 1 2;do
    export PHASE
    hy-smi -d 6 |tee -a result/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
    ./bench J 20 "${libs[@]}" >result/$order-$PHASE.log
  done
  libs=(./bt0.so ./bq4.so)
done
for PHASE in 0 1 2;do
  export PHASE
  bash tools/stamps.sh J bq4 bt0
  mv stamps/J result/stamps-$PHASE
done
echo OK >result/exit.log
