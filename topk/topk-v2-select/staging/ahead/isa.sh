#!/bin/bash
# From the independent replay directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=6
sha256sum --quiet -c ahead/build.sha
mkdir ahead/isa
for n in cc3 ci0 g24;do
 (
  hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "ahead/isa/$n.s" >"ahead/isa/$n.build" 2>&1
  gzip -n "ahead/isa/$n.s"
 ) &
 pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
sha256sum src/{cc3,ci0,g24}.cu ahead/isa/*.s.gz staging/ahead/isa.sh >ahead/isa/isa.sha
