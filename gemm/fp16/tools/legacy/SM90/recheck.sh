#!/usr/bin/env bash
# Execute only after the GPU is free of the profiling process.
set -euo pipefail
export OUT=${OUT:-codex-output/humming-steps}
export PYTHONPATH="$PWD/experiment:$PWD/deps:$PWD" XDG_CACHE_HOME="$PWD/cache" HUMMING_CACHE_DIR="$PWD/cache/steps"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/recheck"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$OUT/recheck/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
trial() {
    local id=$1
    shift
    python tools/SM90/bench.py "recheck/$id" "$@" > "$OUT/recheck/$id.log" 2>&1
    grep '^TIME uniform' "$OUT/recheck/$id.log"
}
# All permutations. Each implementation appears twice at each position.
trial abc humming square_stream thin_stream
trial cba thin_stream square_stream humming
trial bca square_stream thin_stream humming
trial acb humming thin_stream square_stream
trial cab thin_stream humming square_stream
trial bac square_stream humming thin_stream
