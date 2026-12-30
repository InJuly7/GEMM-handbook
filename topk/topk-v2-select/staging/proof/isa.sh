#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c proof/build.sha
mkdir proof/isa
for n in cq1 cu0 cv0 cv1 cv3 cv4;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "proof/isa/$n.s" >"proof/isa/$n.build" 2>&1
  gzip -n "proof/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cu0,cv0,cv1,cv3,cv4}.cu proof/isa/*.s.gz staging/proof/isa.sh >proof/isa/isa.sha
