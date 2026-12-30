#!/bin/bash
# Copy into the probe working directory with distribution.py and tools/stamps.sh.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test -f edge/exit.log
sha256sum -c --quiet bal/build.sha
mkdir more
sha256sum more.sh distribution.py tools/{stamps.sh,check_outputs.py} >more/files.sha
hy-smi -d 6|tee more/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B distribution.py >more/measure.log
# The balanced host expects six libraries. Use the original ak2 for isolated traces.
mv bench bench-balanced
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC src/ak2.cu -o bench >more/ak2.build 2>&1
bash tools/stamps.sh C bs3 g07 g08 g09 g10 g11
mv stamps/C more/
export MODES=C
bash tools/test.sh pmc more src/{bs3,g07,g08,g09,g10,g11}.cu
mv bench bench-ak2
mv bench-balanced bench
echo OK >more/exit.log
