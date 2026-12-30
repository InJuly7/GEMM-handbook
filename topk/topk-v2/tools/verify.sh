#!/bin/bash
# Run in the directory of the final build.
set -eo pipefail
source /opt/dtk/env.sh
source tools/idle.sh
export HIP_VISIBLE_DEVICES=6 PATH=/opt/dtk/rocprofiler/bin:$PATH
files=(mainline/p{00..05}.cu trial/q{06..09}.cu restore/r22.cu)
MODES="H Z F L" ROUNDS=9 bash tools/test.sh time contrast "${files[@]}"
MODES="H Z F L" bash tools/test.sh pmc contrast "${files[@]}"
