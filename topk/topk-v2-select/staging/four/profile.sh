#!/bin/bash
set -eo pipefail
test "$(cat four/exit.log)" = OK
sha256sum --quiet -c four/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard cc3.so g26.so g30.so g31.so staging/four/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >four/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#four/#g' -e 's/a b e f l m/a p q r s w/g' -e 's/bs3,bz4,g12,bz2/cc3,g26,g30,g31/g' -e 's/four\/exit.log/four\/profile.log/'
} >four/collect.sh
bash four/collect.sh
