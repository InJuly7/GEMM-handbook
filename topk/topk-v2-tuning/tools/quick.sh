#!/bin/bash
# Compare one standalone candidate with the upstream-derived control and u3.
set -eo pipefail
: "${DEVICE:?Set DEVICE to an idle gfx938 card}"
root=$(cd "$(dirname "$0")"/.. && pwd)
v=${1:-ci0}
[[ $v =~ ^[a-z]+[0-9]+$ && -f $root/src/$v.cu && $v != u3 ]] || { echo 'Expected a candidate name under src/' >&2; exit 2; }
source /opt/dtk/env.sh
work=$(mktemp -d "${TMPDIR:-/tmp}"/topk-v2-quick-XXXXXX)
echo "Outputs in $work"
cd "$work"
mkdir tools trial src verify acceptance
cp "$root"/../topk-v2/tools/{test,idle}.sh tools/
cp "$root"/tools/{stamps.sh,verify.sh,check_runs.py,repeat.py,plateaus.py,window_cases.py,compact_cases.py} tools/
cp "$root"/../topk-v2/acceptance/check_outputs.py acceptance/
cp "$root"/tools/frontier_extended.py tools/
cp "$root"/../topk-v2/trial/q09.cu trial/
cp "$root"/src/{u3,"$v"}.cu src/
source tools/idle.sh
export HIP_VISIBLE_DEVICES="$DEVICE"
bash tools/test.sh build quick "src/$v.cu" src/u3.cu trial/q09.cu
MODES="${MODES:-C H L A D J I X F}" ROUNDS="${ROUNDS:-11}" bash tools/test.sh time quick q09 u3 "$v"
bash tools/verify.sh
python3 -B tools/window_cases.py "./$v.so" >verify/window.log
python3 -B tools/compact_cases.py "./$v.so" >verify/compact.log
python3 -B tools/plateaus.py "./$v.so" >verify/plateaus.log
PYTHONPATH="$PWD/acceptance" python3 -B tools/frontier_extended.py "./$v.so" >verify/frontier.log
python3 -B tools/repeat.py "./$v.so" >verify/repeat.log
bash tools/stamps.sh C q09 u3 "$v"
python3 -B - <<'PY'
from pathlib import Path
from statistics import median
for p in sorted(Path('quick').glob('forward-*.log')):
    times={}
    for path in [p,p.with_name(p.name.replace('forward','reverse'))]:
        for line in path.read_text().splitlines():
            w=line.split()
            if w and w[0]=='time' and w[3]=='0':
                times.setdefault(Path(w[1]).stem,[]).append(float(w[4]))
    print(p.stem[-1],*(f'{n} {median(v):.2f} us' for n,v in times.items()))
PY
