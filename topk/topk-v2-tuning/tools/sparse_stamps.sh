#!/bin/bash
# Use the exact balanced host from the width sweep. Only one .so per trace.
set -eo pipefail
: "${DEVICE:?}"
step=$1
shift
case "$step" in 256|1024) ;; *) exit 2;; esac
export WIDTH=524288 SPACING=$step
dir=$(mktemp -d "$PWD/sparse-stamps-XXXXXX")
mkdir -p "$dir/tools"
cp tools/{idle,stamps}.sh "$dir/tools/"
cp anchorwide/bench "$dir/bench"
for n; do cp "$n.so" "$dir/";done
(cd "$dir" && bash tools/stamps.sh J "$@")
mkdir -p "stamps/J$step"
cp -r "$dir/stamps/J/." "stamps/J$step/"
sha256sum tools/sparse_stamps.sh anchorwide/bench >"stamps/J$step/sweep.sha256"
