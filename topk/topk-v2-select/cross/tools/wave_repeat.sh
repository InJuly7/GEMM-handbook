#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6 ROUNDS=31 MODES="H C L J P F"
mkdir wave_repeat
sha256sum tools/{wave_repeat.sh,test.sh,idle.sh} bench {f01,bn4,bn1}.so >wave_repeat/files.sha
bash tools/test.sh time wave_repeat src/{f01,bn4,bn1}.cu
echo OK >wave_repeat/exit.log
