#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c moving/build.sha
mkdir moving/isa
for n in cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "moving/isa/$n.s" >"moving/isa/$n.build" 2>&1
  gzip -n "moving/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cw4,cw5,cv4,cx0,cx1,cx2,cx3,cx4,cx5}.cu moving/isa/*.s.gz staging/moving/isa.sh >moving/isa/isa.sha
