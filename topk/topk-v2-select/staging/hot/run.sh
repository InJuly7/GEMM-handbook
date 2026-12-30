#!/bin/bash
# cwd is the completed work directory from packed/replay.sh
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c results/build.sha
mkdir hot
cp staging/src/{g18,g19}.cu src/
cp staging/hot/{spread.py,run.sh} hot/
for n in g18 g19;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >hot/$n.build 2>&1 &
  pids+=("$!")
done
python3 -B hot/spread.py >hot/spread.txt
sed -e 's/aefhlm/aefhlmuvwx/' -e 's/"bs3", "bz4", "g12", "bz2"/"bs3", "g18", "bz4", "g19"/' align.py >hot/align.py
sed -i '/    assert np.array_equal(buf/i\    if m == "v":  # Regroup only this extra check so fixture starts and offsets follow original ids.\n        buf = buf[np.argsort(buf[:, 0])]' hot/align.py
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{bs3,g18,bz4,g19}.cu {bs3,g18,bz4,g19}.so standard custom solo original input-{a,b,e,f,u,v,w,x}.bin hot/{align.py,spread.py,run.sh} >hot/build.sha
for t in window check_outputs align;do
  hy-smi -d 6|tee -a hot/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
  if [[ "$t" == align ]];then
    PYTHONPATH=tools python3 -B hot/align.py >hot/align.log
  else
    python3 -B tools/$t.py ./{bs3,g18,bz4,g19}.so >hot/$t.log
  fi
done
ln -sfn standard bench
MODES="C H D J L" ROUNDS=32 bash tools/test.sh time hot/standard src/{bs3,g18,bz4,g19}.cu
ln -sfn custom bench
MODES="a b c d e f g u v w x l m" ROUNDS=24 bash tools/test.sh time hot/mixed src/{bs3,g18,bz4,g19}.cu
ln -sfn original bench
echo OK >hot/exit.log
