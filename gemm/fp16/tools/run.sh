#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/../../..
track=${1:-mainline}
if [[ $track == all ]]; then
    for batch in leet humming leet_experiments experiments; do
        MAIN_ONLY=0 bash gemm/fp16/tools/run.sh "$batch"
    done
    exit 0
fi
options=()
if [[ ( $track == leet || $track == humming ) && ${MAIN_ONLY:-0} == 1 ]]; then
    options+=(--main-only)
fi
sources=$(python3 -B gemm/fp16/tools/lineage.py "$track" "${options[@]}")
mapfile -t files <<< "$sources"
out=${OUT:?set OUT to a new capture directory}/$track
mkdir -p "$out"
export out
# The second source line records the immutable ID used in the original captures.
measurement_id() { awk 'NR == 2 {print $2; exit}' "$1"; }
export -f measurement_id
source_hashes() {
    local src=$1 deps=(gemm/fp16/benchmark.hpp)
    if grep -Eq '^#include ".*/packed[.]hpp"$' "$src"; then deps+=(gemm/fp16/packed.hpp); fi
    sha256sum "$src" "${deps[@]}"
}
export -f source_hashes
build() {
    local src=$1 k
    k=$(measurement_id "$src")
    mkdir -p "$out/$k"
    nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a -Xptxas=-v "$src" -lcublas -lcuda -o "$out/$k/bench" >"$out/$k/build.log" 2>&1 || { head -25 "$out/$k/build.log"; return 1; }
    cuobjdump -sass "$out/$k/bench" | gzip >"$out/$k/sass.gz"
    source_hashes "$src" >"$out/$k/source.sha"
}
export -f build
if (( $# )); then shift; fi
if (( $# )); then
    files=("$@")
    for src in "${files[@]}"; do
        grep -Fxq -- "$src" <<< "$sources" || { echo "Unknown $track source: $src" >&2; exit 2; }
    done
fi
{
    date -u; nvcc --version; ncu --version; nvidia-smi
} >"$out/env.txt"
if [[ ${BUILD:-1} == 1 ]]; then printf '%s\n' "${files[@]}" | xargs -P 8 -n 1 bash -ec 'build "$1"' _; fi
[[ ${BUILD_ONLY:-0} != 1 ]] || exit 0
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv -lms 250 >"$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for src in "${files[@]}"; do
    k=$(measurement_id "$src")
    source_hashes "$src" | diff -u "$out/$k/source.sha" -
done
if [[ ${TIME:-1} == 1 ]]; then
    for tag in fwd rev aa_fwd aa_rev; do
        for i in "${!files[@]}"; do
            pos=$i
            [[ $tag != *rev ]] || pos=$(("${#files[@]}" - 1 - i))
            k=$(measurement_id "${files[pos]}")
            echo "$tag $k"
            "$out/$k/bench" >"$out/$k/$tag.log" 2>&1 || { cat "$out/$k/$tag.log"; exit 1; }
        done
    done
fi
if [[ ${PROFILE:-1} == 1 ]]; then
    for src in "${files[@]}"; do
        k=$(measurement_id "$src")
        echo "profile $k"
        stem=${src##*/}
        filter="regex:^(gemm|hgemm_mma_.*|gemm_fp16_${stem%.cu})$"
        ncu --set full --cache-control all --clock-control base --replay-mode kernel --import-source yes \
            --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed --kernel-name-base function \
            -k "$filter" -s 5 -c 1 -o "$out/$k" "$out/$k/bench" --profile >"$out/$k/profile.log" 2>&1
        test -s "$out/$k.ncu-rep"
    done
fi
