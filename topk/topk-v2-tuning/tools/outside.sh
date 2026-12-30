#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=${DEVICE:?}
mkdir -p outside/tools outside/results
cp tools/{test.sh,stamps.sh,idle.sh,outside.sh} outside/tools
cd outside
names=(bs3 cc3 ci0 ch1 cl0 cl1 cl2 cl3 cl4 cl5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
for f in ../hot/input-*.bin ../hot/driver ../hot/balanced; do ln -s "$f" "$(basename "$f")";done
sha256sum -c ../hot/compare.sha >results/input-check.txt
sha256sum *.so tools/*.sh driver balanced >results/manifest
ln -s balanced bench
MODES='a b e f l m' ROUNDS=20 bash tools/test.sh time results "${names[@]}"
ln -sfn driver bench
for m in e f;do bash tools/stamps.sh "$m" "${names[@]}";done
MODES='e f' bash tools/test.sh pmc metrics-out "${names[@]}"
