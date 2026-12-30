#!/usr/bin/env bash
# Offline KDA analysis. The output directory must be new for each capture.
set -euo pipefail
cd "$(dirname "$0")"/../..
track=${1:?leet, humming, leet_experiments or experiments}
case "$track" in
    leet) files=(FP16/leet/mainline/*.cu FP16/leet/controls/*.cu) ;;
    leet_experiments) files=(FP16/leet/experiments/*.cu) ;;
    humming) files=(FP16/humming/mainline/*.cu FP16/humming/controls/*.cu) ;;
    experiments) files=(FP16/humming/experiments/*.cu) ;;
    *) echo "Unknown series: $track" >&2; exit 2 ;;
esac
out=${OUT:-codex-output/fp16}/$track
args=()
for src in "${files[@]}"; do
    tag=$(basename "$src" .cu)
    args+=(--report "$out/$tag.ncu-rep" --tag "$tag")
done
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --hotspots --out "$out/kda"
python3 -B FP16/tools/check.py "$track" --out "$(dirname "$out")"
