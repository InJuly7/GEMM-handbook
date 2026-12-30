#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat early/exit.log)" = OK
sha256sum --quiet -c early/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cq1.so cn0.so cn1.so cn3.so cn5.so ck5.so ci0.so staging/early/profile.sh#' \
 -e 's#single/#early/#g;s/P W C H D J/C H I e a g c D J P W b d f h/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,cn0,cn1,cn3,cn5,ck5,ci0/;s/== 469/== 547/' single/collect.sh >early/collect.sh
mkdir early/prof
cd early/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. early
for n in cq1 cn0 cn1 cn3 cn5 ck5 ci0;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/early
cp ../../staging/early/profile.sh staging/early/
bash ../collect.sh
