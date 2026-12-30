#!/bin/bash
set -eo pipefail
test "$(cat hot/exit.log)" = OK
sha256sum --quiet -c hot/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard bs3.so g18.so bz4.so g19.so staging/hot/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >hot/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#hot/#g' -e 's/a b e f l m/a b e f w x/g' -e 's/bs3,bz4,g12,bz2/bs3,g18,bz4,g19/g' -e 's/hot\/exit.log/hot\/profile.log/'
} >hot/collect.sh
bash hot/collect.sh
