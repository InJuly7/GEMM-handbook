#!/bin/bash
# Run from topk-v2-select. Optional argument is the root containing per-round binary archives.
set -eo pipefail
if [[ $# -gt 0 ]];then archive=$(realpath "$1");fi
sha256sum --quiet -c tools/kda.sha
cd staging
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
pids=()
for n in packed hot wide pair generic wave gate4 four probe55 ahead;do
  (
   cd "$n"
   args=()
   if [[ $# -gt 0 ]];then args+=("$archive/$n");fi
   python3 -B ../packed/report.py "${args[@]}" >"$scratch/$n"
   if [[ "$n" == pair ]];then
     python3 -B verify_position.py >"$scratch/position"
   fi
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
(cd ahead && python3 -B verify_isa.py)
(cd gate4 && python3 -B count.py)
(cd four && python3 -B packed_counts.py)
(cd repair_isa && python3 -B inspect_code.py && python3 -B conflicts.py)
python3 -B - "$scratch" <<'PY'
import re,sys
from pathlib import Path
for table in Path(sys.argv[1]).iterdir():
    report=Path("pair" if table.name=="position" else table.name)/"README.md"
    assert table.read_text().strip() in report.read_text(),table
    print("verified",table.name)
for path in [Path("../STATUS.md"),*Path(".").rglob("*.md")]:
    for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if "://" not in link:
            f=path.parent/link.split("#")[0]
            assert f.exists(), (path,link)
PY
