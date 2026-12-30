#!/bin/bash
# From sparse/ in the S3 DTK container.
set -eo pipefail
work=$(mktemp -d /tmp/select-phase-XXXXXXXX)
echo "$work"
mkdir "$work"/{phase,src,tools}
cp phase/{build.sh,check.py,check.sh} "$work/phase/"
cp src/{bq4,bt0}.cu "$work/src/"
cp ../tools/{check_outputs.py,idle.sh} tools/stamps.sh "$work/tools/"
cp host.cu "$work/"
cd "$work"
bash phase/build.sh
bash phase/check.sh
