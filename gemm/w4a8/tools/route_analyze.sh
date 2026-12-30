#!/usr/bin/env bash
# Run KDA in small batches so interrupted transfers can be resumed.
set -euo pipefail
cd "$(dirname "$0")"/../../..
out=${OUT:-codex-output/w4steps}
mkdir -p "$out/kda"
for file in "$out"/*.ncu-rep; do
    name=$(basename "$file" .ncu-rep)
    dest=$out/kda/$name
    if [[ -s $dest/rep.sha ]] && sha256sum -c "$dest/rep.sha" --quiet; then continue; fi
    stage=$(mktemp -d "$out/kda/.collect.XXXXXX")
    python3 -B .agents/skills/kernel-report/scripts/analyze.py --report "$file" --tag "$name" --out "$stage/data" --hotspots
    sha256sum "$file" >"$stage/data/rep.sha"
    if [[ -d $dest ]]; then mv "$dest" "$stage/previous"; fi
    mv "$stage/data" "$dest"
    if [[ ! -d $stage/previous ]]; then rmdir "$stage"; fi
done
if [[ ${RENDER:-1} == 1 ]]; then python3 -B gemm/w4a8/tools/route.py "$out"; fi
