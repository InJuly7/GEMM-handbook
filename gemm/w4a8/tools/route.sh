#!/usr/bin/env bash
# From the repository root. Each collection uses a fresh directory.
set -euo pipefail
cd "$(dirname "$0")"/../../..
export out=${OUT:-codex-output/w4steps}
if [[ -e "$out" ]]; then echo "Choose a fresh OUT directory" >&2; exit 1; fi
mkdir -p "$out"
files=(gemm/w4a8/reference/original.cu gemm/w4a8/steps/*.cu gemm/w4a8/ablations/*.cu gemm/w4a8/performance/*.cu)
if (( $# )); then files=(gemm/w4a8/reference/original.cu gemm/w4a8/steps/s00_mma.cu "$@"); fi
names=()
for src in "${files[@]}";do names+=("$(basename "$src" .cu)"); done
{
    date -u
    nvcc --version
    ncu --version
    nvidia-smi
    find third-party/humming/humming/include/humming -type f -print0 | sort -z | xargs -0 sha256sum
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
    "$out/s00_mma/bench" "$case" "--save=$out/mma-$case.bin" >"$out/s00_mma/$case-golden.log"
    "$out/original/bench" "$case" "--save=$out/$case.bin" >"$out/original/$case-golden.log"
done
cmp "$out/unit.bin" "$out/mma-unit.bin"
measure() {
    local dest=$1
    shift
    local files=("$@") tag i pos name golden log case
    for tag in fwd rev aa_fwd aa_rev; do
        for i in "${!files[@]}"; do
            pos=$i
            [[ $tag != *rev ]] || pos=$(("${#files[@]}"-1-i))
            name=$(basename "${files[pos]}" .cu)
            echo "$tag $name"
            mkdir -p "$dest/$name"
            sha256sum -c "$out/$name/source.sha" >/dev/null
            if [[ $dest != "$out" ]]; then cp "$out/$name/source.sha" "$dest/$name/"; fi
            for case in unit mixed; do
                log="$dest/$name/$tag-$case.log"
                golden="$case.bin"
                if grep -q '^#define HUMMING_MMA_TYPE_ID 0' "${files[pos]}"; then golden="mma-$case.bin"; fi
                timeout 30 "$out/$name/bench" "$case" "--compare=$out/$golden" >"$log" 2>&1 || { cat "$log"; exit 1; }
            done
        done
    done
}
measure "$out" "${files[@]}"
# Reverse the warp specialization change with both persistent scheduling and unrolling fixed.
if [[ -x $out/p09_unroll/bench && -x $out/q11_grid/bench ]]; then
    measure "$out/confirm" gemm/w4a8/performance/{p09_unroll,q11_grid}.cu
fi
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
