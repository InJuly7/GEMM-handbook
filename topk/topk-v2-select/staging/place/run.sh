#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c single/build.sha
mkdir place
cp staging/src/{pad1,cp5,pad2,pad3,pad4}.cu src/
for n in pad1 cp5 pad2 pad3 pad4;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >place/$n.build 2>&1 &
  pids+=("$!")
done
sed 's/strchr("PW",mode)/strchr("FMPQW",mode)/' empty/timed.cu >place/phase.cu
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC place/phase.cu -o place/isolated >place/driver.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{ck5,pad1,cp5,pad2,pad3,pad4}.cu {ck5,pad1,cp5,pad2,pad3,pad4}.so original timed place/{phase.cu,isolated} staging/place/{run.sh,reuse.py,selector_elf.py} tools/check_outputs.py >place/build.sha
python3 -B staging/place/selector_elf.py ck5 pad1 cp5 pad2 pad3 pad4 >place/elf.log
python3 -B - <<'PY'
from pathlib import Path
e={(l[0],l[3]):l for l in map(str.split,Path("place/elf.log").read_text().splitlines())}
assert len(e)==12
assert e["pad1","ragged"][5:]==e["cp5","ragged"][5:]
assert e["ck5","repair"][-1]==e["pad1","repair"][-1]
PY
hy-smi -d 6|tee place/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/place/reuse.py >place/reuse.log
ln -sfn timed bench
trap 'ln -sfn original bench' EXIT
MODES="F M P Q W C H" ROUNDS=24 bash tools/test.sh time place/main src/{ck5,pad1,cp5,pad2,pad3,pad4}.cu
MODES="H C W Q P M F" ROUNDS=36 bash tools/test.sh time place/retest src/{pad3,cp5,pad4,ck5,pad2,pad1}.cu
ln -sfn place/isolated bench
TIMED_PHASE=1 MODES="F M P Q W" ROUNDS=24 bash tools/test.sh time place/select src/{pad4,pad2,ck5,pad1,pad3,cp5}.cu 2>place/select.log
TIMED_PHASE=2 MODES="P W" ROUNDS=24 bash tools/test.sh time place/empty src/{ck5,pad1,cp5,pad2,pad3,pad4}.cu 2>place/empty.log
echo OK >place/exit.log
