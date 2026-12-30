#!/bin/bash
set -eo pipefail
test "$(cat offset/done.log)" = OK
sha256sum --quiet -c offset/build.sha
sha256sum --quiet -c single/boundary.sha
mkdir offset/kda
sed -e 's#original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh#original single/boundary cq1.so g38.so g39.so g40.so cq3.so ck5.so staging/offset/profile.sh#' \
    -e 's#single/config.sha#offset/kda/config.sha#;s#single/status.log#offset/kda/status.log#;s#PWD/single/#PWD/offset/kda/#;s#single/profile.log#offset/kda/profile.log#' \
    -e 's/P W C H D J/P W a d e/;s#name=solo#name=single/boundary#;s/ck5,cq0,cq1,cq3,cq5,ci0/cq1,g38,g39,g40,cq3,ck5/' single/collect.sh >offset/kda/collect.sh
# The six-library event driver requires full cycles or one round. Capture one
# validation pass for the boundary cases using PMC only.
sed -i 's/if \[\[ "$task" == stamp \]\];then/if [[ "$task" == stamp \&\& "$m" == [a-z] ]];then continue;fi\n    if [[ "$task" == stamp ]];then/' offset/kda/collect.sh
bash offset/kda/collect.sh
