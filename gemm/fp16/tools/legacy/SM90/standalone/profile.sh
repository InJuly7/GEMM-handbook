#!/usr/bin/env bash
# Run after test.sh in a new OUT without prior NCU artifacts.
set -euo pipefail
d=${OUT:-codex-output/humming-cuda/final}
mkdir -p "$d/ncu"
metrics=(
    sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed
    sm__ops_path_tensor_op_hmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed
    sm__cycles_active.min
    sm__cycles_active.max
    dram__bytes_read.sum
    lts__t_sector_hit_rate.pct
    smsp__inst_executed.sum
    sm__cycles_elapsed.avg.per_second
)
for n in mma wgmma stream_k group_m split_wait permute_b warpgroup_store; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    timeout 120 compute-sanitizer --error-exitcode 12 --tool memcheck --launch-count 1 \
        --kernel-name kns=_Z4gemm "$d/$n" > "$d/$n.memcheck" 2>&1
    ncu -k 'regex:^gemm$' --kernel-name-base function -s 33 -c 1 --clock-control base \
        --cache-control all --replay-mode kernel --import-source yes \
        --metrics "$(IFS=,; echo "${metrics[*]}")" -o "$d/ncu/$n" "$d/$n" > "$d/ncu/$n.log" 2>&1 || {
        tail -8 "$d/ncu/$n.log"
        exit 1
    }
    test -s "$d/ncu/$n.ncu-rep" || { tail -8 "$d/ncu/$n.log"; exit 1; }
    grep 'Profiling' "$d/ncu/$n.log" | cut -c1-95
done
