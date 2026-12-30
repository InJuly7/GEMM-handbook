#!/bin/bash
# Run from topk-v2-select. Optional argument points to the staging archive.
set -eo pipefail
if [[ $# -gt 0 ]];then archive=$(realpath "$1");fi
sha256sum --quiet -c tools/kda.sha
cd staging
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
for n in empty grid tail single offset early finish proof place widened moving;do
  (
   cd "$n"
   args=()
   if [[ $# -gt 0 ]];then args+=("$archive/$n");fi
   script=report.py
   if [[ "$n" == empty ]];then script=audit.py;fi
   python3 -B "$script" "${args[@]}" >"$scratch/$n"
  )
done
python3 -B - "$scratch" <<'PY'
from pathlib import Path
import sys,re
for p in Path(sys.argv[1]).iterdir():
    report=Path(p.name)/"README.md"
    assert p.read_text().strip() in report.read_text(),p.name
    print("verified",p.name)
for path in [Path("../STATUS.md"),*Path(".").rglob("*.md")]:
    for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if "://" not in link:
            f=path.parent/link.split("#")[0]
            assert f.exists(), (path,link)
PY
