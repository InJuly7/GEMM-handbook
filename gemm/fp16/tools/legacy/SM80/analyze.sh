#!/usr/bin/env bash
# Run from the project root. Optionally pass a results directory and kernel names.
set -euo pipefail
d=${1:-codex-output/sm80-stages}
if (( $# )); then shift; fi
names=$(bash "$(dirname "$0")/series.sh" list "$@")
args=()
while IFS= read -r name; do
  args+=(--report "$d/evidence/ncu/$name.full.ncu-rep" --tag "$name")
done <<< "$names"
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --out "$d/kda" --hotspots
