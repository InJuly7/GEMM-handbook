#!/bin/bash
# Run in cross/ inside the DTK container. Always allocate a new output tree.
set -eo pipefail
source /opt/dtk/env.sh
root=$PWD
work=$(mktemp -d "${WORK_PARENT:-/tmp}/select-replay-XXXXXXXX")
echo "$work"
python3 -B - <<'PY' >"$work/plan"
from pathlib import Path
import ast
tree = ast.parse(Path("tools/report.py").read_text())
schedule, = [ast.literal_eval(s.value) for s in tree.body if isinstance(s,ast.Assign) and s.targets[0].id=="schedule"]
for batch,(modes,names) in schedule.items():
    print(batch,modes,names)
PY
install_scripts() {
  mkdir -p "$1/tools" "$1/src"
  cp "$root"/tools/{audit.sh,all_c.sh,combo_checks.sh,combo_trace.sh,prefix_trace.sh,paired_trace.sh,spread_trace.sh,paired_checks.sh,spread_checks.sh,grouped_trace.sh,grouped_checks.sh,wave_checks.sh,wave_trace.sh,wave_repeat.sh,probe_edge.py,probe_edge.sh,fusion_votes.sh,fusion_trace.sh,fusion_checks.sh,rank_inputs.sh,rank_inputs.py,gate_inputs.py,gate_trace.sh,gate_checks.sh,sweep.sh,votes.sh,votes.py,extended.sh,short_trace.sh,window.py,run.sh,frontier.py,reject.py,extra.sh,metadata.py,metadata.sh,post.sh,reuse.py,trace.sh,test.sh} "$1/tools/"
  cp "$root"/../tools/{idle.sh,audit_inputs.py,standalone.sh,check_outputs.py} "$1/tools/"
}
install_scripts "$work/all"
while read -r batch modes names;do
  if (( $# )) && [[ " $* " != *" $batch "* ]];then continue;fi
  read -ra versions <<<"$names"
  install_scripts "$work/$batch"
  cd "$work/$batch"
  for n in "${versions[@]}";do cp "$root/src/$n.cu" src/;done
  bash tools/run.sh "$batch" "$(echo "$modes"|sed 's/./& /g')" "${versions[@]}"
  cp bench ./*.so "$work/all/"
  if [[ $batch == confirm ]];then final=("${versions[@]}");fi
done <"$work/plan"
if (( $# == 0 ));then
  cd "$work/all"
  cp "$root"/src/*.cu src/
  bash tools/all_c.sh
  bash tools/metadata.sh
  install_scripts "$work/wave_test"
  cp bench ak2.so bn1.so "$work/wave_test/"
  mv {bn4,f01,f02,f03}.so "$work/wave_test/"
  mv src/{bn4,f01,f02,f03}.cu "$work/wave_test/src/"
  install_scripts "$work/fusion_test"
  cp bench ak2.so ay3.so "$work/fusion_test/"
  mv {bh0,bj2,bn1,e01}.so "$work/fusion_test/"
  mv src/{bh0,bj2,bn1,e01}.cu "$work/fusion_test/src/"
  install_scripts "$work/gate_test"
  cp bench ak2.so ay3.so bd2.so bf2.so "$work/gate_test/"
  mv bg1.so "$work/gate_test/"
  mv src/bg1.cu "$work/gate_test/src/"
  install_scripts "$work/grouped_test"
  cp bench ak2.so ay3.so bd2.so "$work/grouped_test/"
  mv bf{1,2}.so "$work/grouped_test/"
  mv src/bf{1,2}.cu "$work/grouped_test/src/"
  install_scripts "$work/paired_test"
  install_scripts "$work/spread_test"
  cp bench ak2.so ay3.so "$work/paired_test/"
  cp bench ak2.so ay3.so d04.so "$work/spread_test/"
  mv bd2.so "$work/paired_test/"
  mv d06.so "$work/spread_test/"
  mv src/bd2.cu "$work/paired_test/src/"
  mv src/d06.cu "$work/spread_test/src/"
  install_scripts "$work/combo_test"
  cp bench ./ak2.so ./ay3.so "$work/combo_test/"
  for n in d{01..05};do
    mv "src/$n.cu" "$work/combo_test/src/"
    mv "$n.so" "$work/combo_test/"
  done
  install_scripts "$work/extended"
  cp bench ./ak2.so ./b32.so "$work/extended/"
  for n in av3 aw1 ay3 ay4 c{01..09};do
    mv "src/$n.cu" "$work/extended/src/"
    mv "$n.so" "$work/extended/"
  done
  install_scripts "$work/later"
  for n in b{37,38,39,40,41,42};do
    mv "src/$n.cu" "$work/later/src/"
    mv "$n.so" "$work/later/"
  done
  WORK=$PWD/individual bash tools/audit.sh
  bash tools/post.sh "${final[@]}"
  cd "$work/later"
  bash tools/extra.sh
  cd "$work/extended"
  bash tools/extended.sh
  bash tools/short_trace.sh ak2 b32 av3 aw1 ay3 ay4 c{01..09}
  cd "$work/combo_test"
  bash tools/combo_checks.sh
  bash tools/combo_trace.sh ak2 ay3 d{01..05}
  bash tools/votes.sh
  bash tools/prefix_trace.sh d03 d02 d01 d04 ay3 ak2
  cd "$work/paired_test"
  bash tools/paired_trace.sh ak2 ay3 bd2
  bash tools/paired_checks.sh
  cd "$work/spread_test"
  bash tools/sweep.sh
  bash tools/spread_trace.sh ak2 d04 d06 ay3
  bash tools/spread_checks.sh
  cd "$work/grouped_test"
  bash tools/grouped_trace.sh ak2 ay3 bd2 bf1 bf2
  bash tools/grouped_checks.sh
  cd "$work/gate_test"
  bash tools/gate_trace.sh ak2 ay3 bd2 bf2 bg1
  bash tools/gate_checks.sh
  cd "$work/fusion_test"
  bash tools/fusion_votes.sh
  bash tools/fusion_trace.sh ak2 ay3 bh0 bj2 bn1 e01
  bash tools/fusion_checks.sh
  bash tools/rank_inputs.sh
  cd "$work/wave_test"
  bash tools/wave_trace.sh ak2 bn1 bn4 f01 f02 f03
  bash tools/wave_checks.sh
  bash tools/probe_edge.sh
  bash tools/wave_repeat.sh
fi
