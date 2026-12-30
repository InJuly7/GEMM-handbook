#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/single/exit.log"
mkdir -p "$d/staging/"{src,place}
cp staging/src/{pad1,cp5,pad2,pad3,pad4}.cu "$d/staging/src/"
cp staging/place/{run.sh,profile.sh,reuse.py,selector_elf.py,disasm.py} "$d/staging/place/"
cd "$d"
bash staging/place/run.sh
python3 -B staging/place/disasm.py
sha256sum staging/place/disasm.py place/*.pc /opt/dtk/aillvm/bin/llvm-objdump >place/pc.sha
bash staging/place/profile.sh
