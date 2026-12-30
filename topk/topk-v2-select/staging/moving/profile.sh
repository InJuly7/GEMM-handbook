#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat moving/exit.log)" = OK
sha256sum --quiet -c moving/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cq1.so cw4.so cw5.so cv4.so cx0.so cx1.so cx2.so cx3.so cx4.so cx5.so staging/moving/profile.sh#' \
 -e 's#single/#moving/#g;s/P W C H D J/C H I e f g a c/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5/;s/== 469/== 781/' single/collect.sh >moving/collect.sh
mkdir moving/prof
cd moving/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. moving
for n in cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/moving
cp ../../staging/moving/profile.sh staging/moving/
bash ../collect.sh
