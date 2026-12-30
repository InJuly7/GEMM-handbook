#!/bin/bash
set -eo pipefail
test "$(cat single/exit.log)" = OK
sha256sum --quiet -c single/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard ck5.so cq0.so cq1.so cq3.so cq5.so ci0.so staging/single/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >single/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#single/#g' -e 's/C H a b e f l m/P W C H D J/g' -e 's/bs3,bz4,g12,bz2/ck5,cq0,cq1,cq3,cq5,ci0/g' -e 's/single\/exit.log/single\/profile.log/'
} |sed 's/== 313/== 469/' >single/collect.sh
bash single/collect.sh
