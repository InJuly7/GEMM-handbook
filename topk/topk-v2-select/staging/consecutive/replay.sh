#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/moving/clamp.log"
mkdir -p "$d/staging/"{src,consecutive}
cp staging/src/{cy0,cy1,cy2,cy3,cy4,cy5}.cu "$d/staging/src/"
cp staging/consecutive/{run.sh,decode.py,profile.sh,isa.sh,drivers.py} "$d/staging/consecutive/"
cd "$d"
bash staging/consecutive/run.sh
bash staging/consecutive/isa.sh
bash staging/consecutive/profile.sh

