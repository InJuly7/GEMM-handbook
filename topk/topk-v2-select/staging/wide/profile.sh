#!/bin/bash
set -eo pipefail
test "$(cat wide/exit.log)" = OK
sha256sum --quiet -c wide/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard bs3.so ca5.so g20.so bv0.so staging/wide/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >wide/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#wide/#g' -e 's/a b e f l m/a b e f w x/g' -e 's/bs3,bz4,g12,bz2/bs3,ca5,g20,bv0/g' -e 's/wide\/exit.log/wide\/profile.log/'
} >wide/collect.sh
bash wide/collect.sh
