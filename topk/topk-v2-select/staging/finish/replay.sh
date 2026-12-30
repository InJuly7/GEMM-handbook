#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/early/risk.log"
mkdir -p "$d/staging/"{src,finish}
cp staging/src/{ct0,ct1,ct4,ct5,cu0,cu2,cu3}.cu "$d/staging/src/"
cp staging/finish/{run.sh,decode.py,profile.sh,risk.py,risk.sh} "$d/staging/finish/"
cd "$d"
bash staging/finish/run.sh
bash staging/finish/profile.sh
bash staging/finish/risk.sh
