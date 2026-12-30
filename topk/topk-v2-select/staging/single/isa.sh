#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c single/build.sha
mkdir single/isa
for n in ck5 cq0 cq1 cq3 cq5 ci0;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "single/isa/$n.s" >"single/isa/$n.build" 2>&1
  gzip -n "single/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{ck5,cq0,cq1,cq3,cq5,ci0}.cu single/isa/*.s.gz staging/single/isa.sh >single/isa/isa.sha
