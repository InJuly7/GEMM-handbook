#!/bin/bash
# Invoke from the fresh run directory printed by staging/run.sh.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6 MODES="C H"
test -f evidence/exit.log
sha256sum -c --quiet evidence/build.sha
mkdir counters
sha256sum pmc.sh >counters/pmc.sha
bash tools/test.sh pmc counters src/{bn4,bs3,bn1,bs1,bs2}.cu
echo OK >counters/exit.log
