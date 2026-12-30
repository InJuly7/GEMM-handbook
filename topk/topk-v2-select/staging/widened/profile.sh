#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat widened/exit.log)" = OK
sha256sum --quiet -c widened/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cq1.so cu0.so cv4.so cw0.so cw1.so cw2.so cw3.so cw4.so cw5.so staging/widened/profile.sh#' \
 -e 's#single/#widened/#g;s/P W C H D J/C H I e f g a c/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,cu0,cv4,cw0,cw1,cw2,cw3,cw4,cw5/;s/== 469/== 703/' single/collect.sh >widened/collect.sh
mkdir widened/prof
cd widened/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. widened
for n in cq1 cu0 cv4 cw0 cw1 cw2 cw3 cw4 cw5;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/widened
cp ../../staging/widened/profile.sh staging/widened/
bash ../collect.sh
