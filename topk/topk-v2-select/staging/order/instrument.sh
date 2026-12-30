#!/bin/bash
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6
mkdir diag
python3 -B instrument.py
for n in g08 g12 g15 g17;do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared diag/$n.cu -o diag/$n.so >diag/$n.build 2>&1 &
 pids+=("$!")
done
hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC diag/clock.cu -o diag/clock >diag/clock.build 2>&1
for pid in "${pids[@]}";do wait "$pid";done
sha256sum instrument.{py,sh} diag/{*.cu,*.so,clock} >diag/build.sha
for i in {1..240};do if test -e prof/exit.log;then break;fi;sleep 1;done
test -f prof/exit.log
sha256sum --quiet -c results/build.sha
for m in a b c d e f g;do
 hy-smi -d 6|tee -a diag/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 ./diag/clock "$m" 1 ./diag/{g08,g12,g15,g17}.so >diag/$m.log
 gzip diag/$m.log
done
echo OK >diag/exit.log
