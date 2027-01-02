#!/usr/bin/env bash
set -euo pipefail
out=${OUT:-codex-output/humming-steps}
for name in register_reuse linear_grid linear_warp flat_weight persistent prefetch_256; do
    (
        d="$out/src/$name"
        mkdir -p "$d"
        printf '#define %s\n#include "dispatch/bridge.cu"\n' "${name^^}" > "$d/entry.cu"
        nvcc -DFP16_SCRATCH -std=c++17 -O3 -lineinfo -arch=sm_90a -Xcompiler -fPIC -Xptxas=-v -I. --shared "$d/entry.cu" shared/cublas.cu -lcublas -o "$d/entry.so" > "$d/build.log" 2>&1
        cuobjdump -sass "$d/entry.so" | gzip > "$d/sass.gz"
    ) &
    jobs_to_wait+=("$!")
done
for pid in "${jobs_to_wait[@]}"; do wait "$pid"; done
