#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/finish/risk.log"
mkdir -p "$d/staging/"{src,proof}
cp staging/src/{cv0,cv1,cv3,cv4}.cu "$d/staging/src/"
cp staging/proof/{run.sh,decode.py,profile.sh,risk.py,risk.sh,isa.sh,floor.sh,floor.py} "$d/staging/proof/"
cd "$d"
bash staging/proof/run.sh
bash staging/proof/isa.sh
bash staging/proof/profile.sh
bash staging/proof/risk.sh
bash staging/proof/floor.sh
