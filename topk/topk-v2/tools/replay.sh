#!/bin/bash
# Run once in a fresh directory containing tools/ and all four source directories.
set -eo pipefail
source tools/idle.sh
series=(mainline/*.cu restore/*.cu)
for f in controls/x*.cu; do
    [[ $f == controls/x_scalar4.cu ]] || series+=("$f")
done
clean=(mainline/*.cu controls/y*.cu controls/x_scalar4.cu restore/r{06,07,22}.cu)
for subdir in extra audit ldsrun; do
    mkdir "$subdir"
    for dir in tools mainline restore controls trial; do ln -s "../$dir" "$subdir/$dir"; done
done
for action in build time pmc; do MODES=C bash tools/test.sh "$action" series "${series[@]}";done
(cd extra; for action in build time pmc; do MODES=C bash tools/test.sh "$action" clean "${clean[@]}";done)
bash tools/supplement.sh
(cd audit
 bash tools/final.sh build
 bash tools/final.sh run
 bash tools/waits.sh
 bash tools/verify.sh
 files=(trial/q09.cu trial/z_ballot.cu trial/z_merge.cu restore/r22.cu)
 for action in time pmc; do MODES=Z ROUNDS=9 bash tools/test.sh "$action" ties "${files[@]}";done)
(cd ldsrun; for action in build time pmc; do MODES=C bash tools/lds.sh "$action";done)
