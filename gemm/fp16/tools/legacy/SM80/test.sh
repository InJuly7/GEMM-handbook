#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../experiments/src/legacy/shared"
out=${OUT:-../../../../../../codex-output/sm80-stages/evidence}
mkdir -p "$out"/{bin,logs,ncu}

build() {
  local name=$1
  sha256sum "${headers[0]}" instructions.hpp launch.hpp main.cu cublas.cu ../../../../benchmark.hpp > "$out/logs/$name.sha256"
  nvcc -O3 -std=c++17 -lineinfo -Xptxas=-v \
    -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90 \
    -D"HGEMM_$name" main.cu cublas.cu -lcublas -o "$out/bin/$name" > "$out/logs/$name.build" 2>&1 ||
    { cat "$out/logs/$name.build"; return 1; }
  cuobjdump -sass "$out/bin/$name" | gzip > "$out/logs/$name.sass.gz"
}

idle() {
  for i in {1..20}; do
    if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] &&
       nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F, '$1>0 || $2>1500 {exit 1}'; then return 0; fi
    sleep 1
  done
  echo "GPU busy" >&2; return 1
}
run() {
  local v=$1 tag=$2
  idle
  nvidia-smi --query-gpu=timestamp,index,name,driver_version,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > "$out/logs/$tag.gpu" &
  local mon=$!
  local status=0
  "$out/bin/$v" > "$out/logs/$tag.run" 2>&1 || status=$?
  kill "$mon" 2>/dev/null || true
  wait "$mon" 2>/dev/null || true
  cat "$out/logs/$tag.run"
  return "$status"
}
profile() {
  local v=$1 tag=$2
  shift 2
  idle
  ncu --set full --import-source yes --cache-control all --clock-control base --replay-mode kernel -k 'regex:^hgemm_' -s 5 -c 1 "$@" -o "$out/ncu/$tag" "$out/bin/$v" --profile > "$out/logs/$tag.ncu" 2>&1 || { tail -15 "$out/logs/$tag.ncu"; return 1; }
  tail -3 "$out/logs/$tag.ncu"
  test -s "$out/ncu/$tag.ncu-rep"
}

headers=(*/"${2:-}".hpp)
if [[ ! ${2:-} =~ ^[a-z][a-z0-9_]*$ || ${#headers[@]} != 1 || ! -f ${headers[0]} ]]; then
  echo "Usage: $0 {build|run|test|profile} kernel_name [log_tag]" >&2
  exit 2
fi
case "$1" in
  build) build "$2" ;;
  run) run "$2" "${3:-$2}" ;;
  test) build "$2"; run "$2" "${3:-$2}" ;;
  profile) profile "$2" "${3:-$2}" "${@:4}" ;;
  *) exit 2 ;;
esac
