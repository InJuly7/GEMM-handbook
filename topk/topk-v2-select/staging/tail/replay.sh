#!/bin/bash
set -eo pipefail
d=$1
test -e "$d/empty/done.log"
mkdir -p "$d/staging/"{src,tail}
cp staging/src/{ck3,ck5}.cu "$d/staging/src/"
cp staging/tail/{run.sh,build.py,profile.sh,metadata.py} "$d/staging/tail/"
cd "$d"
bash staging/tail/run.sh
bash staging/tail/profile.sh
