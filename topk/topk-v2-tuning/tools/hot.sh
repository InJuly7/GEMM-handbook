#!/bin/bash
# Compare four fixed-order and two permuted distributions on card 4.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p hot/tools hot/results
cp tools/{idle.sh,test.sh,stamps.sh,hot.sh} hot/tools
cd hot
names=(bs3 bz2 bz4 ch0 ch1 ch2 ch3 ch4 ch5 ch6)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
python3 -B inputs.py >results/records.txt
python3 -B lower.py >results/lower.txt
sha256sum -c compare.sha >results/input-check.txt
ln -s input-a.bin input-B.bin
for n in driver balanced;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC "$n.cu" -o "$n" >results/"$n.build" 2>&1
done
sha256sum *.so *.cu *.py compare.sha tools/*.sh driver balanced >results/manifest
ln -s balanced bench
MODES='a b e f l m' ROUNDS=20 bash tools/test.sh time results "${names[@]}"
ln -sfn driver bench
for m in e f;do
  bash tools/stamps.sh "$m" "${names[@]}"
done
MODES='e f' bash tools/test.sh pmc metrics "${names[@]}"
