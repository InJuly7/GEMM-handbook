#!/bin/bash
set -eo pipefail
test "$(cat probe55/exit.log)" = OK
sha256sum --quiet -c probe55/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard cc3.so g28.so g32.so g33.so staging/probe55/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >probe55/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#probe55/#g' -e 's/a b e f l m/a b e f r s/g' -e 's/bs3,bz4,g12,bz2/cc3,g28,g32,g33/g' -e 's/probe55\/exit.log/probe55\/profile.log/'
} >probe55/collect.sh
bash probe55/collect.sh
