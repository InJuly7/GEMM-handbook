#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/single/profile.log"
mkdir -p "$d/staging/"{src,early}
cp staging/src/cn{0,1,3,5}.cu "$d/staging/src/"
cp staging/early/{run.sh,decode.py,profile.sh,risk.py,risk.sh} "$d/staging/early/"
cd "$d"
bash staging/early/run.sh
bash staging/early/profile.sh
bash staging/early/risk.sh
