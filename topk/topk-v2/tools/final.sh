#!/bin/bash
set -eo pipefail
source tools/idle.sh
files=(mainline/*.cu trial/*.cu restore/r{00,22}.cu)
if [[ $1 == build ]];then
  bash tools/test.sh build final "${files[@]}"
else
  MODES=C bash tools/test.sh time final "${files[@]}"
  MODES=C bash tools/test.sh pmc final "${files[@]}"
fi
