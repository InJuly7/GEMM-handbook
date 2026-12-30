#!/bin/bash
# After the regular run, keep the first input set and launchers untouched.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
sha256sum -c --quiet results/build.sha
mkdir replicas
sha256sum replicate.sh >replicas/script.sha
for n in bs3 g08 g12 g15 g16 g17;do
 hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S src/$n.cu -o "replicas/$n.s" >"replicas/$n.build" 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
gzip replicas/*.s
for seed in 329730 333826 337922 342018 346114;do
 echo "$seed"
 mkdir "replicas/$seed"
 (
 cd "replicas/$seed"
 sed "s/325634/$seed/g" ../../inputs.py >input.py
 python3 -B input.py >records.txt
 for f in ../../*.so ../../rotating;do ln -s "$f" .;done
 sha256sum input.py input-*.bin rotating *.so >files.sha
 libs=(./{bs3,g08,g12,g15,g16,g17}.so)
 for o in forward reverse;do
   hy-smi -d 6|tee -a status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
   for m in a b c d g;do
     ./rotating "$m" 24 "${libs[@]}" >"$o-$m.log"
   done
   libs=(./{g17,g16,g15,g12,g08,bs3}.so)
 done
 )
done
echo OK >replicas/exit.log
