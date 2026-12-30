#!/bin/bash
# Collect compiler output independently of instrumented and timed launches.
set -eo pipefail
source /opt/dtk/env.sh
mkdir -p isa
export HIP_VISIBLE_DEVICES=6
for n in cc3 g25 g26 g27 g28 g29 g30 g31;do
  (
    hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC --cuda-device-only -S "src/$n.cu" -o "isa/$n.s" >"isa/$n.build" 2>&1
    gzip -n "isa/$n.s"
  ) &
  pids+=("$!")
  if [[ ${#pids[@]} -eq 2 ]];then
    for pid in "${pids[@]}";do wait "$pid";done
    pids=()
  fi
done
sha256sum src/{cc3,g25,g26,g27,g28,g29,g30,g31}.cu isa/*.s.gz staging/repair_isa/build.sh >isa/sources.sha
