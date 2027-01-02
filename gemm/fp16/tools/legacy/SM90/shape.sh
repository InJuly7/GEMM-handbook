#!/usr/bin/env bash
# Run from the same scratch root after tools/SM90/run.sh has prepared Humming and the reference bridge.
set -euo pipefail
export PYTHONPATH="$PWD/experiment:$PWD/deps:$PWD" XDG_CACHE_HOME="$PWD/cache" HUMMING_CACHE_DIR="$PWD/cache/steps"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
d=${SHAPE_OUT:-codex-output/h20-shape}
mkdir -p "$d"
idle() {
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 'GPU busy' >&2; exit 1; }
}
if [[ ${1:-measure} == profile ]]; then
    shift
    mkdir -p "$d/ncu"
    ncu --query-metrics --query-metrics-mode all | gzip > "$d/metrics.gz"
    for name in "$@"; do
        idle
        ncu --profile-from-start off --set full --import-source yes --cache-control all --clock-control base --replay-mode kernel \
          --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed -o "$d/ncu/$name" \
          python tools/SM90/shape.py profile "$name" > "$d/ncu/$name.log" 2>&1 || { tail -15 "$d/ncu/$name.log"; exit 1; }
        test -s "$d/ncu/$name.ncu-rep"
        echo "profiled $name"
    done
    exit
fi
idle
test ! -f "$d/trial0.json" || { echo "Choose a new SHAPE_OUT directory" >&2; exit 1; }
{ nvcc --version; ncu --version; nvidia-smi; } > "$d/env.txt"
sha256sum tools/SM90/{bench.py,variants.py,shape.py,shape.sh} dispatch/bridge.cu shared/{main.cu,cublas.cu,benchmark.hpp} > "$d/hashes.txt"
nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$d/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
for trial in {0..5}; do
    idle
    python tools/SM90/shape.py "$trial" > "$d/trial$trial.log" 2>&1 || { tail -20 "$d/trial$trial.log"; exit 1; }
    tail -1 "$d/trial$trial.log"
done
