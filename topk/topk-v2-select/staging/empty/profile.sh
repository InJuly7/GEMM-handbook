#!/bin/bash
set -eo pipefail
test "$(cat empty/exit.log)" = OK
sha256sum --quiet -c empty/build.sha
# Reuse identical timestamps, PMCs and log checks on the new library order.
{
  sed -n '1,5p' profile.sh
  echo 'sha256sum original solo standard bs3.so ci0.so g35.so g34.so cc3.so g36.so staging/empty/profile.sh "$(command -v rocprof)" "$(command -v hipprof)" >empty/config.sha'
  sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^  if .*name=solo/c\  if [[ "$m" == [a-z] ]];then name=solo;fi' -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#empty/#g' -e 's/C H a b e f l m/P W C D/g' -e 's/bs3,bz4,g12,bz2/bs3,ci0,g35,g34,cc3,g36/g' -e 's/empty\/exit.log/empty\/profile.log/'
} |sed 's/== 313/== 469/' >empty/collect.sh
bash empty/collect.sh
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
hy-smi -d 6|tee empty/reuse.status|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
sha256sum staging/empty/reuse.py tools/check_outputs.py >empty/reuse.sha
PYTHONPATH=tools python3 -B staging/empty/reuse.py >empty/reuse.log
echo OK >empty/done.log
