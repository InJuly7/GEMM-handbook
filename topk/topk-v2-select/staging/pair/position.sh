#!/bin/bash
# Run after pair/profile.sh with uninterrupted access to card 6.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c pair/build.sha
mkdir pair/position
cd pair/position
ln -s ../../input-q.bin .
ln -s input-q.bin input-B.bin
ln -s ../../custom bench
for n in g20 g21 g22 g23;do ln -s ../../$n.so .;done
cp ../../staging/pair/position.{py,sh} .
python3 -B position.py ..
sha256sum position.* bench input-*.bin *.so >position.sha
MODES="q i j k" ROUNDS=32 bash ../../tools/test.sh time . ../../src/{g22,g23,g21,g20}.cu
echo OK >exit.log
