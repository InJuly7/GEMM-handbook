#!/usr/bin/env bash
# Offline KDA analysis. The output directory must be new for each capture.
set -euo pipefail
cd "$(dirname "$0")"/../../..
track=${1:-mainline}
if [[ $track == all ]]; then
    for batch in leet humming leet_experiments experiments; do
        MAIN_ONLY=0 bash gemm/fp16/tools/analyze.sh "$batch"
    done
    exit 0
fi
sources=$(python3 -B gemm/fp16/tools/lineage.py "$track")
mapfile -t files <<< "$sources"
out=${OUT:?set OUT to the capture directory}/$track
args=()
for src in "${files[@]}"; do
    tag=$(awk 'NR == 2 {print $2; exit}' "$src")
    args+=(--report "$out/$tag.ncu-rep" --tag "$tag")
done
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --hotspots --out "$out/kda"
python3 -B gemm/fp16/tools/check.py "$track" --out "$(dirname "$out")"
