#!/bin/bash
# Run from topk-v2-select under DTK, with S3 device 6 idle.
set -eo pipefail
source /opt/dtk/env.sh
export DEVICE=6 HIP_VISIBLE_DEVICES=6
w=$(mktemp -d "$PWD/ordering-XXXXXXXX")
echo "$w"
mkdir "$w"/{src,tools,results}
cp staging/src/{bs3,g08,g12,g15,g16,g17}.cu "$w/src/"
cp cross/src/ak2.cu "$w/base.cu"
cp staging/order/{driver.cu,inputs.py,run.sh} "$w/"
cp tools/{idle.sh,check_outputs.py} cross/tools/{test.sh,window.py} staging/balance.py "$w/tools/"
cd "$w"
source tools/idle.sh
python3 -B inputs.py >results/records.txt
ln -s input-a.bin input-B.bin
cp driver.cu src/ak2.cu
python3 -B tools/balance.py
cp balanced.cu results/rotating.cu
cp base.cu src/ak2.cu
python3 -B tools/balance.py
cp balanced.cu results/standard.cu
names=(bs3 g08 g12 g15 g16 g17)
for n in "${names[@]}";do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >results/$n.build 2>&1 &
 pids+=("$!")
done
for host in rotating standard driver;do
 path=results/$host.cu
 if [[ $host == driver ]];then path=driver.cu;fi
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC "$path" -o "$host" >results/$host.build 2>&1
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/*.cu driver.cu results/{rotating,standard}.cu tools/* inputs.py run.sh *.so rotating standard driver input-[a-g].bin >results/build.sha
for t in window check_outputs;do
 hy-smi -d 6|tee -a results/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 python3 -B tools/$t.py ./{g15,g16,g17}.so >results/$t.log
done
ln -s rotating bench
MODES="a b c d e f g" ROUNDS=24 bash tools/test.sh time results src/{bs3,g08,g12,g15,g16,g17}.cu
ln -sfn standard bench
MODES="C H" ROUNDS=24 bash tools/test.sh time results/standard src/{bs3,g08,g12,g15,g16,g17}.cu
ln -sfn driver bench
echo OK >results/exit.log
