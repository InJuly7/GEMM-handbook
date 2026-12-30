#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/widened/risk.log"
mkdir -p "$d/staging/"{src,moving}
cp staging/src/{cx0,cx1,cx2,cx3,cx4,cx5}.cu "$d/staging/src/"
cp staging/moving/{run.sh,decode.py,profile.sh,risk.py,risk.sh,isa.sh,drivers.py,clamp.py,clamp.sh} "$d/staging/moving/"
cd "$d"
bash staging/moving/run.sh
bash staging/moving/isa.sh
bash staging/moving/profile.sh
bash staging/moving/clamp.sh
