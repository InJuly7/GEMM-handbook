#!/usr/bin/env bash
# Analyze the eight full GEMM captures from run.sh offline.
set -euo pipefail
cd "$(dirname "$0")"/../../..
out=${OUT:-codex-output/w4a8}
args=()
for src in gemm/w4a8/{mainline,controls,reference}/*.cu; do
    name=$(basename "$src" .cu)
    args+=(--report "$out/$name.ncu-rep" --tag "$name")
done
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --out "$out/kda" --hotspots
python3 -B gemm/w4a8/tools/report.py --out "$out"
