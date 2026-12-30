#!/bin/bash
set -eo pipefail
test "$(cat wave/exit.log)" = OK
sha256sum --quiet -c wave/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard cc3.so g25.so g26.so g27.so staging/wave/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >wave/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#wave/#g' -e 's/a b e f l m/D J a q t w/g' -e 's/bs3,bz4,g12,bz2/cc3,g25,g26,g27/g' -e 's/wave\/exit.log/wave\/profile.log/'
} >wave/collect.sh
bash wave/collect.sh
