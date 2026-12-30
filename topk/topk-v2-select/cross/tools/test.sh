#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
device=${DEVICE:-6}
export HIP_VISIBLE_DEVICES=$device
dest=$2
mkdir -p "$dest"
idle() {
  hy-smi -d "$device" |tee -a "$dest/status.log" |awk -v dev="$device" '$1==dev && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
}
compile() {
  set -e
  name=$(basename "$1" .cu)
  flags=(-std=c++20 -O3 --offload-arch=gfx938 -fPIC)
  hipcc "${flags[@]}" -shared "$1" -o "$name.so" >"$dest/$name.build" 2>&1
  hipcc "${flags[@]}" --cuda-device-only -S "$1" -o "$name.s" >>"$dest/$name.build" 2>&1
  gzip -c "$name.s" >"$dest/$name.s.gz"
  sha256sum "$1" "$name.so" "$name.s" >"$dest/$name.sha"
}
export -f compile
export dest

action=$1
shift 2
if [[ $action = build ]];then
  { hipcc --version; cat /opt/dtk/.info/version-dev; hy-smi --showdriverversion; hy-smi -d "$device" --showclocks; sha256sum "$(command -v hipprof)" tools/test.sh; } >"$dest/env.log"
  printf '%s\n' "$@" |xargs -n1 -P8 bash -c 'compile "$1"' _
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC "$1" -o bench >"$dest/bench.build" 2>&1
  sha256sum bench "$1" >>"$dest/env.log"
  exit
fi
libs=()
reverse=()
for f; do
  lib=./$(basename "$f" .cu).so
  libs+=("$lib")
  reverse=("$lib" "${reverse[@]}")
done
case "$action" in
time)
  idle
  ./bench B 1 "${libs[@]}" >"$dest/B.log"
  for order in forward reverse; do
    for m in ${MODES:-C H Z F L};do
      idle
      echo "$order $m"
      ./bench "$m" "${ROUNDS:-13}" "${libs[@]}" >"$dest/$order-$m.log" &
      pid=$!
      while kill -0 "$pid" 2>/dev/null;do
        hy-smi -d "$device" --showclocks |grep 'sclk clock' >>"$dest/$order-$m.clock"
        sleep 1
      done
      wait "$pid"
    done
    libs=("${reverse[@]}")
  done;;
pmc)
  for m in ${MODES:-C H Z F L};do
    for kind in pmc pmc-read pmc-write; do
      idle
      d=$PWD/$dest/$kind-$m
      mkdir -p "$d"
      echo "$d"
      hipprof --"$kind" --pmc-type 3 --kernel-name topk_ -d "$d" -o "$d/metrics" "$PWD/bench" "$m" pmc "${libs[@]}" >"$d/run.log" 2>&1
      test -s "$d/metrics.csv"
    done
  done;;
esac
