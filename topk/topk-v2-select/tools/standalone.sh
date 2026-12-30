#!/usr/bin/env bash
# Run from topk-v2 with the DTK environment loaded. Use a private work directory.
set -eo pipefail
: "${DEVICE:?select an idle HCU}"
work=${WORK:-$(mktemp -d)}
mkdir -p "$work"
export work HIP_VISIBLE_DEVICES="$DEVICE"
build_one() {
    set -e
    local hash name dir
    hash=$(sha256sum "$1" | cut -d' ' -f1)
    name=$(basename "$1")
    dir="$work/$hash"
    mkdir -p "$dir"
    cp "$1" "$dir/$name"
    cd "$dir"
    if [[ ! -x test ]]; then
        hipcc -O3 -std=c++20 --offload-arch=gfx938 "$name" -o test >compile.log 2>&1 || {
            tail compile.log >&2
            exit 1
        }
    fi
}
export -f build_one
if (( $# == 0 )); then set -- */*.cu; fi
printf '%s\n' "$@" | xargs -n1 -P "${JOBS:-6}" bash -c 'build_one "$1"' _
hy-smi -d "$DEVICE" | awk -v d="$DEVICE" '$1==d && $6=="0%" && $7+0==0 {ok=1} END{exit !ok}'
for file in "$@"; do
    hash=$(sha256sum "$file" | cut -d' ' -f1)
    (
        cd "$work/$hash"
        ./test B >boundary.log
        ./test C 1 >target.log
        grep -q '^ok self .* 98304 ' boundary.log
        grep -q '^ok self .* 1753088 ' target.log
        test "$(grep -c '^time self ' target.log)" = 2
        test "$(grep -c '^stage self ' target.log)" = 9
        echo "$file $hash $(sha256sum test | cut -d' ' -f1) B+C ok"
    )
done
