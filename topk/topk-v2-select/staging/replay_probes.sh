#!/bin/bash
# Run from topk-v2-select/ on an idle S3 card 6 in the DTK container.
set -eo pipefail
case "${1:?choose probes, refine or adaptive}" in
  probes) stem=probe;;
  refine) stem=refine;;
  adaptive) stem=adaptive;;
  *) exit 2;;
esac
log=$(mktemp)
bash "staging/$stem.sh" |tee "$log"
d=$(head -n 1 "$log")
test -f "$d/bal/exit.log"
bash "staging/${stem}_edge.sh" "$d"
if [[ "$1" == adaptive ]];then cp staging/adaptive/{more.sh,mixed.py} "$d/";else cp "staging/$1"/{more.sh,distribution.py} "$d/";fi
cp sparse/tools/stamps.sh "$d/tools/"
if [[ "$1" == refine ]];then cp staging/refine/mixed.{py,sh} "$d/";fi
if [[ "$1" == adaptive ]];then cp staging/adaptive/repeat.{py,sh} "$d/";fi
cd "$d"
bash more.sh
if [[ "$1" == refine ]];then bash mixed.sh;fi
if [[ "$1" == adaptive ]];then bash repeat.sh;fi
