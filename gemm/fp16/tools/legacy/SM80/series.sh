#!/usr/bin/env bash
# Accept a stage directory or a list of implementation names.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
cd "$scripts/../../../experiments/src/legacy/shared"
cmd=$1
shift
if (( $# == 0 )) || [[ $# == 1 && $1 =~ ^[a-z][a-z0-9_]*$ && -d $1 ]]; then
  if (( $# )); then
    headers=("$1"/*.hpp)
  else
    headers=(*/*.hpp)
  fi
  [[ -f ${headers[0]} ]] || { echo "No kernel headers found" >&2; exit 2; }
  names=("${headers[@]##*/}")
  set -- "${names[@]%.hpp}"
fi
case "$cmd" in
  list) printf '%s\n' "$@" ;;
  build) printf '%s\n' "$@" | xargs -P4 -n1 "$scripts/test.sh" build ;;
  test)
    "$scripts/series.sh" build "$@"
    for name in "$@"; do
      echo "$name"
      "$scripts/test.sh" run "$name"
    done ;;
  time)
    for round in r1 r2 aa; do
      for ((i=1; i<=$#; i++)); do
        j=$i
        if [[ $round == r2 ]]; then j=$(($#+1-i)); fi
        name=${!j}
        echo "$round $name"
        "$scripts/test.sh" run "$name" "$name.$round"
      done
    done ;;
  ncu)
    for name in "$@"; do
      "$scripts/test.sh" profile "$name" "$name.full" --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed
    done ;;
  *) exit 2 ;;
esac
