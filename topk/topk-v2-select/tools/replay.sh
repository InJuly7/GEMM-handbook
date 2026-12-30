#!/bin/bash
# Run from the chapter on an idle S3 device 6. New output lives only in WORK.
set -eo pipefail
source /opt/dtk/env.sh
root=$PWD
work=${WORK:-$(mktemp -d)}
mkdir -p "$work"
work=$(realpath "$work")
echo "$work"
batches=(first second third fourth fifth sixth seventh eighth ninth control layout register combined keys masks confirm)
if (( $# ));then batches=("$@"); fi
for batch in "${batches[@]}";do
  unset PROBE
  case "$batch" in
    first) names=(q09 r22 s0{1..5}); modes=CHZFLU;;
    second) names=(q09 s02 s06 s07 s08 s09 s10); modes=CUFHZL;;
    third) names=(q09 s1{0..5}); modes=CUFHZL;;
    fourth) names=(q09 s02 s09 s10 s11 s16); modes=CUFHZL;;
    fifth) names=(q09 r22 s11 s17 s18 s19 s20); modes=RTSMPFC;;
    sixth) names=(q09 s11 s16 s21 s22 s23 s24); modes=CUFHZLPM;;
    seventh) names=(q09 s11 s16 s21 s23 s2{5..9}); modes=CFUAWDJ; export PROBE=probe;;
    eighth) names=(q09 s02 s09 s11 s16 s23 s29 s3{0..4}); modes=CUFHZLRTSMPWA; export PROBE=probe;;
    ninth) names=(q09 s26 s28 s3{3..8}); modes=CQVAWUFHZL; export PROBE=stress;;
    control) names=(q09 s16 s19 s29 s3{3..8}); modes=CRITOKXDJ; export PROBE=short;;
    layout) names=(q09 s34 s36 s39 s40 s41); modes=CKXQVUFHZL; export PROBE=short;;
    register) names=(q09 s35 s36 s4{2..6}); modes=CRITOF; export PROBE=short;;
    combined) names=(q09 r22 s39 s40 s{47..52}); modes=CRITOKXQVUFHZLAWSMPDJ; export PROBE=short;;
    keys) names=(q09 s40 s48 s5{3..7}); modes=CRITOFU; export PROBE=short;;
    masks) names=(q09 r22 s40 s52 s57 s{58..62}); modes=CRITOUHZFL; export PROBE=short;;
    confirm) names=(q09 r22 s59 s60 s{63..66}); modes=CRITOKXQVUFHZLAWSMPDJ; export PROBE=short;;
    *) echo "Unknown batch: $batch" >&2; exit 2;;
  esac
  mkdir "$work/run-$batch"
  cp -r "$root"/{tools,src} "$work/run-$batch/"
  (cd "$work/run-$batch"; MODES="$(echo "$modes"|sed 's/./& /g')" bash tools/queue.sh "$batch" "${names[@]}")
  if [[ $batch == masks || $batch == confirm ]]; then
    (cd "$work/run-$batch"; source tools/idle.sh
     hy-smi -d 6 | awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
     HIP_VISIBLE_DEVICES=6 python3 tools/mask_inputs.py ./*.so |tee "$batch/mask.log")
  fi
  if [[ $batch == confirm ]];then
    (cd "$work/run-$batch"; source tools/idle.sh
     hy-smi -d 6 | awk '$1==6 && $6=="0%" && $7+0==0{ok=1}END{exit !ok}'
     HIP_VISIBLE_DEVICES=6 python3 -B tools/reuse.py ./*.so |tee confirm/reuse.log)
  fi
done
if (( $# == 0 ));then
  cd "$work"
  cp -r "$root"/{tools,src} .
  cp run-first/bench .
  for file in run-*/*.so; do
    if [[ -f ${file##*/} ]]; then cmp "$file" "${file##*/}"; else cp "$file" .;fi
  done
  bash tools/verify.sh
  bash tools/waits.sh
  cp run-confirm/bench ./bench
  bash tools/trace.sh
  bash tools/single.sh
fi
