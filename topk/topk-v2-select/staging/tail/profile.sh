#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
test -s tail/exit.log
sha256sum --quiet -c tail/build.sha
hy-smi -d 6|tee -a tail/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
PYTHONPATH=tools python3 -B staging/tail/metadata.py >tail/meta.log
{
 sed -n '1,5p' profile.sh
 echo 'sha256sum original tail/solo bs3.so cc3.so ci0.so ck3.so ck5.so g24.so staging/tail/profile.sh staging/tail/metadata.py "$(command -v rocprof)" "$(command -v hipprof)" >tail/config.sha'
 sed -n '/^checkcard(){/,$p' profile.sh |sed -e '/^checkcard$/d' -e '/^PYTHONPATH=/d' -e 's#extra/#tail/#g' -e 's/C H a b e f l m/C H a b c d e g/' -e 's/bs3,bz4,g12,bz2/bs3,cc3,ci0,ck3,ck5,g24/g' -e 's/tail\/exit.log/tail\/profile.log/' -e 's/== 313/== 469/' -e 's/name=solo/name=tail\/solo/'
} >tail/collect.sh
for m in a b c d e f g h;do test -s tail/input-$m.bin;done
# Use a dedicated directory so the custom driver sees only the new records.
mkdir tail/prof
for n in bs3 cc3 ci0 ck3 ck5 g24;do ln -s ../../$n.so tail/prof/;done
cd tail/prof
ln -s ../../original .
ln -s ../../tools .
ln -s .. tail
for m in a b c d e f g h;do ln -s ../input-$m.bin .;done
mkdir -p staging/tail
cp ../../staging/tail/{profile.sh,metadata.py} staging/tail/
bash ../collect.sh
