#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
mkdir -p audit
sha256sum tools/{check_outputs.py,audit_inputs.py,standalone.sh,frontier.py,reject.py,audit.sh} >audit/scripts.sha
idle() {
    hy-smi -d 6|tee -a audit/status.log |awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
}
idle
WORK=$PWD/individual bash tools/standalone.sh src/*.cu |tee audit/standalone.log
idle
python3 -B tools/reject.py |tee audit/reject.log
valid=()
for lib in ./*.so;do
  if [[ ! $lib =~ /b(1[6-9]|2[0-5])\.so$ ]];then valid+=("$lib");fi
done
for script in audit_inputs frontier;do
  idle
  python3 -B tools/"$script".py "${valid[@]}" |tee "audit/$script.log"
done
