#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
unset PREFIX_PEAK
sha256sum --quiet -c moving/build.sha
mkdir consecutive
cp staging/src/{cy0,cy1,cy2,cy3,cy4,cy5}.cu src/
for n in cy0 cy1 cy2 cy3 cy4 cy5;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >consecutive/$n.build 2>&1 &
  pids+=("$!")
done
python3 -B staging/consecutive/drivers.py
for n in standard;do
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC consecutive/$n.cu -o consecutive/$n >consecutive/$n.build 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.cu {cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.so original tail/solo consecutive/{standard,standard.cu} staging/consecutive/{run.sh,decode.py,drivers.py} tools/{window.py,check_outputs.py} tail/input-{a..h}.bin >consecutive/build.sha
test "$(cat moving/clamp.log)" = OK
for t in decode check_outputs;do
 hy-smi -d 6|tee -a consecutive/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 if [[ "$t" == decode ]];then
 PYTHONPATH=tools python3 -B staging/consecutive/decode.py >consecutive/decode.log
 else
 python3 -B tools/$t.py ./{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.so >consecutive/$t.log
 fi
done

ln -sfn consecutive/standard bench
root=$PWD
trap 'cd "$root";ln -sfn original bench' EXIT
MODES="I C H X Z" ROUNDS=20 bash tools/test.sh time consecutive/main src/{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.cu
MODES="X H C I Z" ROUNDS=20 bash tools/test.sh time consecutive/retest src/{cy1,cy4,cv4,cy3,cu0,cy5,cy0,cx3,cy2,cw4}.cu
PREFIX_PEAK=1 MODES=I ROUNDS=20 bash tools/test.sh time consecutive/prefix src/{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.cu
echo OK >consecutive/exit.log
