#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c consecutive/build.sha
mkdir consecutive/isa
for n in cv4 cx3 cu0 cw4 cy0 cy1 cy2 cy3 cy4 cy5;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "consecutive/isa/$n.s" >"consecutive/isa/$n.build" 2>&1
  gzip -n "consecutive/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cv4,cx3,cu0,cw4,cy0,cy1,cy2,cy3,cy4,cy5}.cu consecutive/isa/*.s.gz staging/consecutive/isa.sh >consecutive/isa/isa.sha
