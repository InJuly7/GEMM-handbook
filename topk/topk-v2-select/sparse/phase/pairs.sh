#!/bin/bash
# From sparse/ inside S3.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
d=$(mktemp -d "$PWD/pairs-XXXXXXXX")
echo "$d"
mkdir "$d"/{src,tools,phase,data}
cp ../tools/{idle.sh,check_outputs.py} "$d/tools/"
cp src/{bt0,bt2}.cu "$d/src/"
cp phase/pairs.{py,sh} "$d/phase/"
cd "$d"
source tools/idle.sh
for n in bt0 bt2;do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >data/$n.build 2>&1
done
sha256sum phase/* tools/* src/* *.so >data/build.sha
hy-smi -d 6|tee data/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B phase/pairs.py >data/pairs.log
echo OK >data/exit.log
