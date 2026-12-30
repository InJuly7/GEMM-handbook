#!/bin/bash
set -eo pipefail
source tools/idle.sh
files=(restore/r00.cu controls/h*.cu)
bash tools/test.sh "$1" lds "${files[@]}"
