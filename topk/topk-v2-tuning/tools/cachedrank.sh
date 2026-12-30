#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p cachedrank/tools cachedrank/results
cp tools/{test.sh,stamps.sh,idle.sh,cachedrank.sh} cachedrank/tools
cd cachedrank
names=(ck5 cq1 cm0 cr2 cs0 cs1 cs2 cs3 cs4 cs5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
for f in ../hot/input-*.bin ../hot/driver ../hot/balanced; do ln -s "$f" "$(basename "$f")";done
sha256sum -c ../hot/compare.sha >results/input-check.txt
sha256sum *.so tools/*.sh driver balanced >results/manifest
ln -s balanced bench
MODES='a b e f l m' ROUNDS=20 bash tools/test.sh time results "${names[@]}"
ln -sfn driver bench
for m in e f l m;do bash tools/stamps.sh "$m" "${names[@]}";done
MODES='e f l m' bash tools/test.sh pmc metrics-cachedrank "${names[@]}"
