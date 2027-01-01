#!/usr/bin/env bash
# Select one idle SM80 or SM90 GPU. Profiling is optional.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
cd "$scripts/../../../experiments/src/legacy/shared"
export OUT=${OUT:-../../../../../../codex-output/sm80-stages/evidence}
mkdir -p "$OUT"
if [[ -e "$OUT/env.txt" ]]; then echo 'Select a new OUT directory.' >&2; exit 1; fi
{ nvcc --version; nvidia-smi; } > "$OUT/env.txt"
"$scripts/series.sh" build
"$scripts/series.sh" time | tee "$OUT/timing.txt"
if [[ ${1:-} == --profile ]]; then
  ncu --version >> "$OUT/env.txt"
  ncu --query-metrics --query-metrics-mode all | gzip > "$OUT/metrics.gz"
  "$scripts/series.sh" ncu | tee "$OUT/profile.txt"
fi
