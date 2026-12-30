#!/bin/bash
set -eo pipefail
test "$(cat gate4/exit.log)" = OK
sha256sum --quiet -c gate4/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard cc3.so g26.so g28.so g29.so staging/gate4/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >gate4/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#gate4/#g' -e 's/a b e f l m/D J a t y z/g' -e 's/bs3,bz4,g12,bz2/cc3,g26,g28,g29/g' -e 's/gate4\/exit.log/gate4\/profile.log/'
} >gate4/collect.sh
bash gate4/collect.sh
