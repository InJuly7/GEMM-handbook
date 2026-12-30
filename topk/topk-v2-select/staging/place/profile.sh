#!/bin/bash
set -eo pipefail
test "$(cat place/exit.log)" = OK
sha256sum --quiet -c place/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard ck5.so pad1.so cp5.so pad2.so pad3.so pad4.so staging/place/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >place/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#place/#g' -e 's/C H a b e f l m/F M P Q W C H/g' -e 's/bs3,bz4,g12,bz2/ck5,pad1,cp5,pad2,pad3,pad4/g' -e 's/place\/exit.log/place\/profile.log/'
} |sed 's/== 313/== 469/' >place/collect.sh
bash place/collect.sh
