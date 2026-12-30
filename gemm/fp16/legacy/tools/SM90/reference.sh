#!/usr/bin/env bash
set -euo pipefail
d=${REFERENCE_OUT:-codex-output/humming-cuda/reference}
test ! -e "$d/trial0.json" || { echo "Select a fresh REFERENCE_OUT directory" >&2; exit 1; }
mkdir -p "$d"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export SHAPE_OUT="$d" PYTHONPATH="$PWD/tools/SM90:$PWD/experiment:$PWD/deps:$PWD" XDG_CACHE_HOME="$PWD/cache" HUMMING_CACHE_DIR="$PWD/cache/steps" PYTHONDONTWRITEBYTECODE=1
for trial in 0 1 2; do
python -P - "$trial" > "$d/trial$trial.log" 2>&1 <<'PY'
import sys,shape
shape.CONFIGS["both"]=shape.CONFIGS["split_wait"] | dict(raster_group_m=8)
shape.CONFIGS["humming_mma"]=shape.bench.SPECS["humming_mma"][2]
shape.main(sys.argv[1], ["humming_mma","both"])
PY
tail -1 "$d/trial$trial.log"
done
