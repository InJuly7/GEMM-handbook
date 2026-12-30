#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/proof/risk.log"
mkdir -p "$d/staging/"{src,widened}
cp staging/src/{cw0,cw1,cw2,cw3,cw4,cw5}.cu "$d/staging/src/"
cp staging/widened/{run.sh,decode.py,profile.sh,risk.py,risk.sh,isa.sh,pairs.py,pairs.sh} "$d/staging/widened/"
cd "$d"
bash staging/widened/run.sh
bash staging/widened/isa.sh
bash staging/widened/profile.sh
bash staging/widened/pairs.sh
