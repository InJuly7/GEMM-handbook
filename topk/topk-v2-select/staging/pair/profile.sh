#!/bin/bash
set -eo pipefail
test "$(cat pair/exit.log)" = OK
sha256sum --quiet -c pair/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard g20.so g21.so g22.so g23.so staging/pair/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >pair/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#pair/#g' -e 's/a b e f l m/a e p r t z/g' -e 's/bs3,bz4,g12,bz2/g20,g21,g22,g23/g' -e 's/pair\/exit.log/pair\/profile.log/'
} >pair/collect.sh
bash pair/collect.sh
