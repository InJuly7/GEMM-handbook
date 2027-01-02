#!/usr/bin/env bash
# Run in a scratch copy of shared, dispatch, tools and third-party/humming/humming (or humming).
set -euo pipefail
export OUT=${OUT:-codex-output/humming-steps}
export PYTHONPATH="$PWD/experiment:$PWD/deps:$PWD" XDG_CACHE_HOME="$PWD/cache" HUMMING_CACHE_DIR="$PWD/cache/steps"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"
idle() {
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
        echo "GPU busy" >&2
        exit 1
    fi
}
prepare() {
    local source=third-party/humming/humming
    [[ -d "$source" ]] || source=humming
    test ! -e experiment/humming
    mkdir -p experiment
    cp -r "$source" experiment/
    sed -i 's/assert self.b_dtype.num_bits <= 8$/assert self.b_dtype.num_bits <= 8 or self.b_dtype == self.a_dtype == dtypes.float16/' experiment/humming/kernel/humming.py
    sed -i '/^            "--dopt=on",$/a\            "-lineinfo",' experiment/humming/jit/compiler.py
    for f in kernel/humming.py jit/compiler.py; do
        diff -u "$source/$f" "experiment/humming/$f" || test "$?" = 1
    done > "$OUT/experiment.diff"
}
measure() {
    idle
    { nvcc --version; ncu --version; nvidia-smi; } > "$OUT/env.txt"
    sha256sum shared/{benchmark.hpp,instructions.hpp,main.cu,cublas.cu,launch.hpp,experiments/register_reuse.hpp} dispatch/*.{cu,hpp} tools/SM90/*.{py,sh} > "$OUT/hashes.txt"
    nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$OUT/gpu.csv" &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true' EXIT
    for round in r1 r2 aa; do
        idle
        python tools/SM90/bench.py "$round" > "$OUT/$round.log" 2>&1 || { tail -16 "$OUT/$round.log"; exit 1; }
        grep -E '^TIME uniform (register_reuse|wgmma|humming|thin_stream) ' "$OUT/$round.log"
    done
    kill "$mon" 2>/dev/null || true
    trap - EXIT
}
profile() {
    mkdir -p "$OUT/ncu"
    ncu --query-metrics --query-metrics-mode all | gzip > "$OUT/metrics.gz"
    for name in "$@"; do
        idle
        ncu --profile-from-start off --set full --import-source yes --cache-control all --clock-control base --replay-mode kernel \
            --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed -k 'regex:^(hgemm_|humming)' -c 1 \
            -o "$OUT/ncu/$name" python tools/SM90/bench.py profile "$name" > "$OUT/ncu/$name.log" 2>&1 || { tail -12 "$OUT/ncu/$name.log"; exit 1; }
        test -s "$OUT/ncu/$name.ncu-rep"
        echo "profiled $name"
    done
}
case ${1:-all} in
    all) prepare; bash tools/SM90/build.sh; measure ;;
    measure) measure ;;
    profile) shift; profile "$@" ;;
    *) exit 2 ;;
esac
