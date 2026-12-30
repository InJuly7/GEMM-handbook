#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
test "$(cat consecutive/exit.log)" = OK
sha256sum --quiet -c consecutive/build.sha
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original tail/solo cv4.so cx3.so cu0.so cw4.so cy0.so cy1.so cy2.so cy3.so cy4.so cy5.so staging/consecutive/profile.sh#' \
 -e 's#single/#consecutive/#g;s/P W C H D J/I C H X Z/;s/name=solo/name=tail\/solo/;s/ck5,cq0,cq1,cq3,cq5,ci0/cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5/;s/== 469/== 781/' single/collect.sh >consecutive/collect.sh
mkdir consecutive/prof
cd consecutive/prof
ln -s ../../original .
ln -s ../../tail .
ln -s ../../tools .
ln -s .. consecutive
for n in cv4 cx3 cu0 cw4 cy0 cy1 cy2 cy3 cy4 cy5;do ln -s ../../$n.so .;done
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/consecutive
cp ../../staging/consecutive/profile.sh staging/consecutive/
bash ../collect.sh
