#!/usr/bin/env bash
# Run from the repository root.
set -euo pipefail
d=${OUT:-codex-output/humming-cuda/final}
test ! -e "$d" || { echo "Select a fresh OUT directory" >&2; exit 1; }
mkdir -p "$d"
exec 2> >(tee "$d/commands.log" >&2)
set -x
names=(mma wgmma stream_k group_m split_wait permute_b warpgroup_store)
flags=(-O3 -std=c++17 -arch=sm_90a -lineinfo -Xptxas=-v)
{ nvcc --version; nvidia-smi; } > "$d/env.txt"
legacy=gemm/fp16/experiments/src/legacy
sha256sum gemm/fp16/benchmark.hpp "$legacy"/cooperative.hpp "$legacy"/standalone/*.cu gemm/fp16/tools/legacy/SM90/standalone/test.sh "$legacy"/shared/{main.cu,cublas.cu,launch.hpp,instructions.hpp,experiments/register_reuse.hpp} > "$d/hashes.txt"
build() {
    local n=$1
    shift
    nvcc "${flags[@]}" "$@" -lcublas -o "$d/$n" > "$d/$n.build" 2>&1 || { cat "$d/$n.build" >&2; return 1; }
    cuobjdump -sass "$d/$n" | gzip > "$d/$n.sass.gz"
}
for n in "${names[@]}"; do
    build "$n" "$legacy/standalone/$n.cu" &
    jobs_to_wait+=("$!")
done
build register_reuse -DHGEMM_register_reuse "$legacy"/shared/main.cu "$legacy"/shared/cublas.cu
for pid in "${jobs_to_wait[@]}"; do wait "$pid"; done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$d/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
names=(register_reuse "${names[@]}")
for round in fwd rev aa_fwd aa_rev; do
    for i in "${!names[@]}"; do
        if [[ $round == *rev ]]; then n=${names[-1-i]}; else n=${names[i]}; fi
        log="$d/$round.$n.log"
        timeout 60 "$d/$n" > "$log" 2>&1 || { cat "$log" >&2; exit 1; }
        echo "$round $n $(grep -o 'median_ms=[0-9.]*' "$log"|xargs)"
    done
done
