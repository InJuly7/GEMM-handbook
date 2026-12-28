#!/usr/bin/env bash
# Fixed 2x2 interaction check. Run from the same root as tools/SM90/shape.sh.
set -euo pipefail
export SHAPE_OUT=${SHAPE_OUT:-codex-output/h20-shape}/cross
export PYTHONPATH="$PWD/tools/SM90:$PWD/experiment:$PWD/deps:$PWD" XDG_CACHE_HOME="$PWD/cache" HUMMING_CACHE_DIR="$PWD/cache/steps"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$SHAPE_OUT"
test ! -e "$SHAPE_OUT/trial0.json"
nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$SHAPE_OUT/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
for trial in {0..7}; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    python -P - "$trial" > "$SHAPE_OUT/trial$trial.log" 2>&1 <<'PY'
import sys
import shape
shape.CONFIGS['both'] = shape.CONFIGS['split_wait'] | dict(raster_group_m=8)
shape.main(sys.argv[1], ['square_stream', 'split_wait', 'raster8', 'both', 'repeat'])
PY
    tail -1 "$SHAPE_OUT/trial$trial.log"
done
kill "$mon"
trap - EXIT
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
ncu --profile-from-start off --set full --import-source yes --cache-control all --clock-control base --replay-mode kernel \
  --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed -o "$SHAPE_OUT/both" \
  python -P - > "$SHAPE_OUT/both.log" 2>&1 <<'PY'
import shape
shape.CONFIGS['both'] = shape.CONFIGS['split_wait'] | dict(raster_group_m=8)
shape.main("profile", ["both"])
PY
