#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat proof/exit.log)" = OK
sha256sum --quiet -c proof/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cq1.so cu0.so cv0.so cv1.so cv3.so cv4.so staging/proof/profile.sh#' \
 -e 's#single/#proof/#g;s/P W C H D J/C H I e f g a c/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,cu0,cv0,cv1,cv3,cv4/;s/== 469/== 469/' single/collect.sh >proof/collect.sh
mkdir proof/prof
cd proof/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. proof
for n in cq1 cu0 cv0 cv1 cv3 cv4;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/proof
cp ../../staging/proof/profile.sh staging/proof/
bash ../collect.sh
