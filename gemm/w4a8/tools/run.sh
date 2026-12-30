#!/usr/bin/env bash
# From the repository root. Each collection uses a fresh directory.
set -euo pipefail
cd "$(dirname "$0")"/../../..
export out=${OUT:-codex-output/w4a8}
if [[ -e "$out" ]]; then echo "Choose a fresh OUT directory" >&2; exit 1; fi
mkdir -p "$out"
files=(gemm/w4a8/reference/original.cu gemm/w4a8/mainline/{scalar,bits,table,prmt}.cu gemm/w4a8/controls/*.cu)
names=()
for src in "${files[@]}";do names+=("$(basename "$src" .cu)"); done
{
    date -u
    nvcc --version
    ncu --version
    nvidia-smi
    sha256sum third-party/humming/humming/include/humming/{datatype/dequant_fused,mma/wgmma,kernel/humming_ws,kernel/process}.cuh
} >"$out/env.txt"
build() {
    local src=$1 name
    name=$(basename "$src" .cu)
    mkdir -p "$out/$name"
    nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -Ithird-party/humming/humming/include \
        -Xptxas=-v "$src" -lcublas -lcuda -o "$out/$name/bench" >"$out/$name/build.log" 2>&1 || { head -30 "$out/$name/build.log"; return 1; }
    cuobjdump -sass "$out/$name/bench" | gzip >"$out/$name/sass.gz"
    sha256sum "$src" >"$out/$name/source.sha"
}
export -f build
printf '%s\n' "${files[@]}" | xargs -P 6 -n 1 bash -ec 'build "$1"' _
for case in unit mixed;do
    "$out/original/bench" "$case" "--save=$out/$case.bin" >"$out/original/$case-golden.log"
done
for tag in fwd rev aa_fwd aa_rev;do
    for i in "${!names[@]}";do
        pos=$i
        [[ $tag != *rev ]] || pos=$(("${#names[@]}"-1-i))
        name=${names[pos]}
        echo "$tag $name"
        sha256sum -c "$out/$name/source.sha" >/dev/null
        for case in unit mixed;do
            log="$out/$name/$tag-$case.log"
            "$out/$name/bench" "$case" "--compare=$out/$case.bin" >"$log" 2>&1 || { cat "$log"; exit 1; }
        done
    done
done
if [[ ${PROFILE:-1} == 1 ]]; then
    for name in "${names[@]}";do
        echo "profile $name"
        ncu --set full --cache-control all --clock-control base --replay-mode kernel --import-source yes \
            --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed \
            --kernel-name-base function -k 'regex:^humming$' -s 5 -c 1 -o "$out/$name" \
            "$out/$name/bench" mixed --profile >"$out/$name/profile.log" 2>&1
        test -s "$out/$name.ncu-rep"
    done
fi
