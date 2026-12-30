#!/bin/bash
# Run from sparse/ on S3 in the DTK container.
set -eo pipefail
work=$(mktemp -d /tmp/select-tail-XXXXXXXX)
echo "$work"
cp -r tools src host.cu "$work/"
cp ../tools/{idle.sh,check_outputs.py} "$work/tools/"
cp ../cross/src/bg1.cu "$work/src/"
cd "$work"
bash tools/measure.sh
bash tools/validate.sh
