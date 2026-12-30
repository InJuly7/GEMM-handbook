# Source before tools/test.sh to wait out delayed VRAM release after hipprof.
hy-smi() {
    if [[ $# == 2 && $1 == -d ]];then
      for attempt in {1..15};do
        report=$(command hy-smi "$@")
        if awk -v d="$2" '$1==d && $6=="0%" && $7+0==0{ok=1}END{exit !ok}' <<<"$report";then break;fi
        sleep 2
      done
      echo "$report"
    else
      command hy-smi "$@"
    fi
}
export -f hy-smi
