#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat finish/exit.log)" = OK
sha256sum --quiet -c finish/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cq1.so cn0.so ct0.so ct1.so ct4.so ct5.so cu0.so cu2.so cu3.so staging/finish/profile.sh#' \
 -e 's#single/#finish/#g;s/P W C H D J/C H I e f g a/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,cn0,ct0,ct1,ct4,ct5,cu0,cu2,cu3/;s/== 469/== 703/' single/collect.sh >finish/collect.sh
mkdir finish/prof
cd finish/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. finish
for n in cq1 cn0 ct0 ct1 ct4 ct5 cu0 cu2 cu3;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/finish
cp ../../staging/finish/profile.sh staging/finish/
bash ../collect.sh
