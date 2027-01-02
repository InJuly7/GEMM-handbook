#!/usr/bin/env bash
# Run on one idle H20. The confirmation build differs only in the two fill seeds.
set -euo pipefail
cd "$(dirname "$0")"/../../..
dest=${OUT:?set OUT to a new directory}
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
gpu=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)
idle() {
    [[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) ]] || {
        echo "Busy GPU $gpu" >&2
        exit 1
    }
}
idle
{ date -u; nvcc --version; nvidia-smi -i "$gpu"; } >"$dest/env.txt"
for batch in primary confirm; do
    dir=$dest/$batch
    mkdir "$dir"
    nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version --format=csv,noheader >"$dir/gpu.csv"
    for name in next_a mma_prepacked; do
        path=$dir/$name
        mkdir "$path"
        src=gemm/fp16/mainline/$name.cu
        if [[ $name == mma_prepacked ]]; then src=gemm/fp16/experiments/src/intermediate/$name.cu; fi
        files=("$src" gemm/fp16/benchmark.hpp)
        if [[ $name == mma_prepacked ]]; then files+=(gemm/fp16/packed.hpp); fi
        cp --parents "${files[@]}" "$path/"
        if [[ $batch == confirm ]]; then
            sed -i -e 's/0x12345678u/0x51ab03f7u/' -e 's/0x9abcdef0u/0xc26ed941u/' "$path/gemm/fp16/benchmark.hpp"
        fi
        (
            cd "$path"
            sha256sum "${files[@]}" >source.sha
            nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a "$src" -lcublas -o bench >build.log 2>&1 || { cat build.log; exit 1; }
            cuobjdump -sass bench | gzip >sass.gz
        )
    done
    for tag in fwd rev aa_fwd aa_rev; do
        order=(next_a mma_prepacked)
        if [[ "$tag" == *rev ]]; then order=(mma_prepacked next_a); fi
        for name in "${order[@]}"; do
            idle
            echo "$tag $name" | tee -a "$dir/order.log"
            nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv,noheader >>"$dir/clocks.csv"
            "$dir/$name/bench" >"$dir/$name/$tag.log" 2>&1
            grep median_ms "$dir/$name/$tag.log"
        done
    done
done
