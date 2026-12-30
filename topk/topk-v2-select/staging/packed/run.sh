#!/bin/bash
# From topk-v2-select on S3.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 DEVICE=6
w=$(mktemp -d "$PWD/packed-XXXXXXXX")
echo "$w"
mkdir "$w"/{src,tools,results}
cp staging/src/{bs3,bz4,bz2,g12}.cu cross/src/ak2.cu "$w/src/"
cp staging/packed/{build.py,run.sh} staging/order/{inputs.py,driver.cu} "$w/"
cp tools/{idle.sh,check_outputs.py} cross/tools/{test.sh,window.py} sparse/tools/stamps.sh "$w/tools/"
cd "$w"
python3 -B build.py
names=(bs3 bz4 g12 bz2)
for n in "${names[@]}";do
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC -shared src/$n.cu -o $n.so >results/$n.build 2>&1 &
 pids+=("$!")
done
for n in standard custom original;do
 path=results/$n.cu
 if [[ $n == original ]];then path=src/ak2.cu;fi
 hipcc -O3 -std=c++20 --offload-arch=gfx938 -fPIC "$path" -o "$n" >results/$n.build 2>&1 &
 pids+=("$!")
done
python3 -B inputs.py >results/records.txt
sed -e 's/-1 + 2\*\*-24/-1 - 2**-23/' -e 's/"abcdefg"/"hijklmn"/' -e 's/"e": 2047, "f": 1536/"l": 2047, "m": 1536/' -e 's/np.argsort(-x,/np.argsort(-np.r_[x,np.full(24575,-1,np.float32)],/' inputs.py >lower.py
grep -q 'hijklmn' lower.py
grep -q '2\*\*-23' lower.py
python3 -B lower.py >results/lower.txt
cp lower.py results/
ln -s input-a.bin input-B.bin
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/*.cu driver.cu results/{custom,standard}.cu tools/* inputs.py lower.py build.py run.sh *.so standard original custom input-[a-n].bin >results/build.sha
for t in window check_outputs;do
 hy-smi -d 6|tee -a results/status.log|awk '$1==6&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
 python3 -B tools/$t.py ./{bs3,bz4,g12,bz2}.so >results/$t.log
done
ln -s standard bench
MODES="C H D J" ROUNDS=32 bash tools/test.sh time results/standard src/{bs3,bz4,g12,bz2}.cu
ln -sfn custom bench
MODES="a b c d e f g h i l m" ROUNDS=24 bash tools/test.sh time results/mixed src/{bs3,bz4,g12,bz2}.cu
ln -sfn original bench
echo OK >results/exit.log
