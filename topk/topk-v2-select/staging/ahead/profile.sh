#!/bin/bash
set -eo pipefail
test "$(cat ahead/exit.log)" = OK
sha256sum --quiet -c ahead/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard bs3.so cc3.so ci0.so g24.so staging/ahead/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >ahead/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#ahead/#g' -e 's/a b e f l m/D J a b f m/g' -e 's/bs3,bz4,g12,bz2/bs3,cc3,ci0,g24/g' -e 's/ahead\/exit.log/ahead\/profile.log/'
} >ahead/collect.sh
bash ahead/collect.sh
