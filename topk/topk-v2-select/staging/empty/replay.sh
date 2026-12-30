#!/bin/bash
set -eo pipefail
d=$1
test -s "$d/ahead/profile.log"
mkdir -p "$d/staging/"{src,empty}
cp staging/src/{g34,g35,g36}.cu "$d/staging/src/"
cp staging/empty/{run.sh,driver.py,profile.sh,reuse.py} "$d/staging/empty/"
cd "$d"
bash staging/empty/run.sh
bash staging/empty/profile.sh
