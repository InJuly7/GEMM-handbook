#!/usr/bin/env bash
# Use from an empty scratch directory containing demos/, native/ and tools/.
set -eo pipefail
source /opt/dtk/env.sh
ulimit -c 0
export PATH=/opt/dtk/rocprofiler/bin:$PATH
mkdir -p raw
idle() {
    hy-smi | tee -a raw/idle.log | awk '$1~/^[0-7]$/ && $6=="0%" && $7+0==0{ok++} END{exit ok!=8}'
}
idle
if [[ ! -x bench ]]; then
    { hipcc --version; cat /opt/dtk/.info/version-dev; echo; hy-smi --showdriverversion
      hy-smi -d 3 --showclocks; rocminfo | grep -E "^Agent |^  (Name|Marketing Name|Node|BDFID|Compute Unit):"
      sha256sum demos/*.cpp native/{build.py,collect.sh} tools/{build.py,measure.inc,extra.sh}
    } >raw/env.log
    python3 native/build.py >bench.cpp
    flags=(-std=c++17 --offload-arch=gfx938 -O3 -gline-tables-only)
    hipcc "${flags[@]}" demos/native.cpp -o standalone > raw/build.log 2>&1
    hipcc "${flags[@]}" bench.cpp -o runbench >>raw/build.log 2>&1
    hipcc "${flags[@]}" --cuda-device-only -S bench.cpp -o bench.s >>raw/build.log 2>&1
    gzip -c bench.s >raw/bench.s.gz
    mv runbench bench
    sha256sum bench.cpp bench standalone >>raw/env.log
fi
one() {
    local dest=$1
    shift
    if [[ ! -s "$dest.log" ]]; then
        idle
        echo "$dest"
        "$@" >"$dest.tmp" &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            hy-smi -d 3 --showclocks | grep 'sclk clock' >>"$dest.clock"
            sleep 0.4
        done
        wait "$pid"
        mv "$dest.tmp" "$dest.log"
    fi
}
for mode in 0 1; do one "raw/standalone-$mode" ./standalone 1769 3 "$mode"; done
for pages in 1769 256; do
    for order in forward reverse; do
        for mode in 0 1; do
            one "raw/$order-$pages-$mode" ./bench "$pages" 3 "$mode" "$order"
        done
    done
done
for pages in 1769 256; do
    for mode in 0 1; do
        for kind in pmc pmc-read pmc-write; do
            dest="$PWD/raw/$kind-$pages-$mode"
            [[ -e "$dest/ok" ]] && continue
            idle
            mkdir "$dest"
            echo "$dest"
            timeout 45 hipprof --"$kind" --pmc-type 3 --kernel-name mqa -d "$dest" -o "$dest/metrics" \
                "$PWD/bench" "$pages" 3 "$mode" pmc >"$dest/run.log" 2>&1
            test "$(wc -l <"$dest/metrics.csv")" = 10
            touch "$dest/ok"
        done
    done
done
# Same event groups as the independent 12-version campaign. Here there are nine targets.
sed 's/ = 13$/ = 10/' tools/extra.sh >groups.sh
bash groups.sh
echo DONE
