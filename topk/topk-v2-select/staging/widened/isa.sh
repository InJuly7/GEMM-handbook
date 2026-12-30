#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c widened/build.sha
mkdir widened/isa
for n in cq1 cu0 cv4 cw0 cw1 cw2 cw3 cw4 cw5;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "widened/isa/$n.s" >"widened/isa/$n.build" 2>&1
  gzip -n "widened/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cq1,cu0,cv4,cw0,cw1,cw2,cw3,cw4,cw5}.cu widened/isa/*.s.gz staging/widened/isa.sh >widened/isa/isa.sha
