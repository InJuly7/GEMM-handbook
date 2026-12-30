#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p scorefloor/tools scorefloor/results
cp tools/{test.sh,stamps.sh,idle.sh,scorefloor.sh} scorefloor/tools
cd scorefloor
names=(ci0 ck5 cm0 cl3 cr0 cr1 cr2 cr3 cr4 cr5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
for f in ../hot/input-*.bin ../hot/driver ../hot/balanced; do ln -s "$f" "$(basename "$f")";done
sha256sum -c ../hot/compare.sha >results/input-check.txt
sha256sum *.so tools/*.sh driver balanced >results/manifest
ln -s balanced bench
MODES='a b e f l m' ROUNDS=20 bash tools/test.sh time results "${names[@]}"
ln -sfn driver bench
for m in e f l m;do bash tools/stamps.sh "$m" "${names[@]}";done
MODES='e f l m' bash tools/test.sh pmc metrics-scorefloor "${names[@]}"
