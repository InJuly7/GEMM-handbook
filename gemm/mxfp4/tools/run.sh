#!/usr/bin/env bash
# Run from repository root. Use a fresh output directory for each reproduction.
set -euo pipefail
out=codex-output/mxfp4
mkdir -p "$out"
export PYTHONPATH="$PWD/third-party/humming:${PYTHONPATH:-}"
export HUMMING_DISABLE_NVRTC_PCH=1 PYTHONDONTWRITEBYTECODE=1
export HUMMING_CACHE_DIR="${HUMMING_CACHE_DIR:-$PWD/$out/cache}"
forward=(scalar bits prmt dp4a)
reverse=(dp4a prmt bits scalar)
gemm=(python -P -u gemm/mxfp4/tools/gemm.py)
{
    date -u
    nvidia-smi
    nvcc --version
    ncu --version
    python -P -c 'import torch,humming; print(torch.__version__,humming.__file__)'
    sha256sum gemm/mxfp4/kernels/*.cu gemm/mxfp4/tools/{run.sh,gemm.py}
} > "$out/env.txt"
for k in "${forward[@]}"; do
    mkdir -p "$out/$k"
    nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a -Xptxas=-v "gemm/mxfp4/kernels/$k.cu" -o "$out/$k/micro" 2>"$out/$k/build.log"
    cuobjdump -sass "$out/$k/micro" > "$out/$k/micro.sass"
done
for tag in fwd rev aa_fwd aa_rev; do
    versions=("${forward[@]}")
    [[ $tag != *rev ]] || versions=("${reverse[@]}")
    echo "Timing $tag"
    "${gemm[@]}" "$tag" original "${versions[@]}" > "$out/$tag.log"
    for case in unit mixed; do
        for k in "${versions[@]}"; do
            "$out/$k/micro" "$case" > "$out/$k/micro-$tag-$case.json"
        done
    done
done
for k in original "${forward[@]}"; do
    cuobjdump -sass "$out/$k/kernel.cubin" > "$out/$k/gemm.sass"
done
sha256sum "$out"/*/kernel.cubin
if [[ ${PROFILE:-1} == 1 ]]; then
    capture=(ncu --set full --cache-control all --clock-control base --replay-mode kernel --import-source yes
        --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed --kernel-name-base function -s 5 -c 1)
    for k in original "${forward[@]}"; do
        echo "Profiling $k"
        "${capture[@]}" -k 'regex:^humming$' -o "$out/gemm_$k" "${gemm[@]}" profile "$k" > "$out/gemm_$k.log" 2>&1
        test -s "$out/gemm_$k.ncu-rep"
        if [[ $k != original ]]; then
            "${capture[@]}" -k 'regex:^transform_b$' -o "$out/micro_$k" "$out/$k/micro" mixed > "$out/micro_$k.log" 2>&1
            test -s "$out/micro_$k.ncu-rep"
        fi
    done
fi
