#!/bin/bash
# Run from a DTK machine with the three sibling directories available.
set -eo pipefail
: "${DEVICE:?Set DEVICE to an idle gfx938 card}"
source /opt/dtk/env.sh
root=$(cd "$(dirname "$0")"/.. && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}"/topk-v2-replay-XXXXXX)
echo "Outputs in $work"
cd "$work"
mkdir -p verify tools src restore trial topk-v2-select/{src,tools} acceptance
cp "$root"/../topk-v2/tools/{test,idle}.sh tools/
cp "$root"/tools/{profile.sh,stamps.sh,verify.sh,check_runs.py,radix_edges.cu} tools/
cp "$root"/../topk-v2/acceptance/check_outputs.py acceptance/
cp "$root"/../topk-v2-select/tools/audit_inputs.py topk-v2-select/tools/
cp "$root"/../topk-v2-select/src/s34.cu topk-v2-select/src/
cp "$root"/../topk-v2/restore/r22.cu restore/
cp "$root"/../topk-v2/trial/q09.cu trial/
cp "$root"/src/{e0,f2}.cu src/
source tools/idle.sh
bash tools/test.sh build comparison src/f2.cu src/e0.cu topk-v2-select/src/s34.cu trial/q09.cu restore/r22.cu
MODES="${MODES:-C H Z F L D J I U N R T S M P X Y K Q V W}" ROUNDS=${ROUNDS:-9} bash tools/test.sh time comparison r22 q09 s34 e0 f2
bash tools/profile.sh p3 s34 e0 f2
export HIP_VISIBLE_DEVICES="$DEVICE"
hipcc -std=c++20 -O3 --offload-arch=gfx938 tools/radix_edges.cu -o edges >verify/edges.build 2>&1
./edges >verify/edges.txt
PYTHONPATH=$PWD/acceptance python3 -B topk-v2-select/tools/audit_inputs.py ./q09.so ./s34.so ./e0.so ./f2.so >verify/stash.log
cp "$root"/tools/read_probe.cu tools/
hipcc -std=c++20 -O3 --offload-arch=gfx938 tools/read_probe.cu -o read_probe
./read_probe >verify/read.txt
# The balanced candidate adds A and O controls to the benchmark.
cp "$root"/src/l2.cu src/
cp "$root"/../topk-v2-select/src/s40.cu topk-v2-select/src/
cp "$root"/tools/mixed.py tools/
bash tools/test.sh build extended src/l2.cu topk-v2-select/src/s40.cu
MODES="${EXTENDED_MODES:-C A O R T F S M P U N I D J H Z L X Y K Q V W}" ROUNDS=9 bash tools/test.sh time extended r22 q09 s40 f2 l2
bash tools/profile.sh p4 l2 s40
PYTHONPATH=$PWD/acceptance python3 -B topk-v2-select/tools/audit_inputs.py ./q09.so ./s40.so ./f2.so ./l2.so >verify/slots.log
python3 -B tools/mixed.py ./r22.so ./q09.so ./s40.so ./f2.so ./l2.so >verify/mixed.jsonl
cp "$root"/src/i2.cu src/
bash tools/test.sh build confirm src/i2.cu
MODES="${FINAL_MODES:-C O A R T F S M P Q W U N K V Y X I D J Z H L}" ROUNDS=11 bash tools/test.sh time confirm r22 q09 s40 l2 i2
bash tools/profile.sh p5 i2
MODES='O R F' bash tools/test.sh pmc counts q09 l2 i2
python3 -B tools/mixed.py ./q09.so ./l2.so ./i2.so >verify/mixed-final.jsonl
PYTHONPATH=$PWD/acceptance python3 -B topk-v2-select/tools/audit_inputs.py ./i2.so >verify/short-slots.log
cp "$root"/tools/repeat.py tools/
python3 -B tools/repeat.py ./q09.so ./l2.so ./i2.so >verify/repeat.log
MODES='C O' ROUNDS=31 bash tools/test.sh time repeat r22 q09 s40 l2 i2
MODES=A ROUNDS=41 bash tools/test.sh time redo r22 q09 s40 l2 i2
cp "$root"/src/{g0,g1,g2,a5,b0,b5,c3}.cu src/
cp "$root"/../topk-v2-select/src/s02.cu topk-v2-select/src/
bash tools/test.sh build historical topk-v2-select/src/s02.cu src/{g0,g1,g2,a5,b0,b5,c3}.cu
cp "$root"/src/{u0,u1,u2,u3,u5,ab0,ab1,ab2,ac0,ac1,ac2}.cu src/
bash tools/test.sh build r22 src/u[01235].cu
MODES='A O R T C' ROUNDS=9 bash tools/test.sh time r22 q09 i2 src/u[01235].cu
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./l2.so ./i2.so ./u3.so >verify/mixed-repeat.jsonl
bash tools/test.sh build r23 src/ab*.cu
MODES='A O R T C F' ROUNDS=11 bash tools/test.sh time r23 q09 i2 u3 src/ab*.cu
bash tools/profile.sh p6 u3
MODES='O R F' bash tools/test.sh pmc count6 i2 u3 ab1
bash tools/test.sh build r24 src/ac*.cu
MODES='C H Z D J L F' ROUNDS=9 bash tools/test.sh time r24 q09 u3 src/ac*.cu
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=13 bash tools/test.sh time sweep q09 s40 i2 u3
cp "$root"/src/{ad,ae,af,ag}?.cu src/
cp "$root"/tools/plateaus.py tools/
cp "$root"/../topk-v2-select/src/s66.cu topk-v2-select/src/
bash tools/test.sh build r25 src/ad?.cu
MODES='C H Z D J L F' ROUNDS=9 bash tools/test.sh time r25 u3 src/ad?.cu
python3 -B tools/repeat.py ./u3.so ./ad?.so >verify/repeat-r25.log
bash tools/test.sh build r26 src/ae?.cu
MODES='D J C H Z I L' ROUNDS=9 bash tools/test.sh time r26 u3 src/ae?.cu
bash tools/test.sh build rs topk-v2-select/src/s66.cu
bash tools/test.sh build r27 src/af?.cu
MODES='A O R T C F' ROUNDS=11 bash tools/test.sh time r27 u3 s66 src/af?.cu
python3 -B tools/repeat.py ./af?.so >verify/repeat-r27.log
bash tools/test.sh build r28 src/ag?.cu
MODES='I C F H X D J L' ROUNDS=9 bash tools/test.sh time r28 q09 u3 s66 src/ag?.cu
python3 -B tools/plateaus.py ./u3.so ./ag?.so >verify/plateaus.log
cp "$root"/src/{ah,aj}?.cu src/
bash tools/test.sh build r29 src/ah?.cu
MODES='D J I C X H F' ROUNDS=9 bash tools/test.sh time r29 u3 src/ah?.cu
python3 -B tools/plateaus.py ./ah?.so >verify/plateaus-r29.log
bash tools/test.sh build r30 src/aj?.cu
MODES='C I X D J H L F' ROUNDS=9 bash tools/test.sh time r30 u3 ag1 src/aj?.cu
python3 -B tools/plateaus.py ./aj?.so >verify/plateaus-r30.log
bash tools/stamps.sh C u3 q09 s02 s34 s40 s66 g1 a5 f2 l2 i2 ag1 g0 g2 b0 b5 c3 e0 aj2
bash tools/stamps.sh I u3 ag1 s66 aj2
bash tools/stamps.sh D u3 ag1 ae1 aj2
bash tools/stamps.sh X u3 aj2
bash tools/stamps.sh O u3 i2 s66
cp "$root"/src/ak?.cu src/
bash tools/test.sh build r31 src/ak?.cu
MODES='I X C H F D J Z L' ROUNDS=9 bash tools/test.sh time r31 u3 aj2 src/ak?.cu
python3 -B tools/plateaus.py ./ak?.so >verify/plateaus-r31.log
python3 -B tools/repeat.py ./aj2.so ./ak?.so >verify/repeat-r31.log
MODES='I X D' bash tools/test.sh pmc peaks u3 aj2 ak2
cp "$root"/src/{al,am}?.cu src/
cp "$root"/tools/window_cases.py tools/
bash tools/test.sh build r32 src/al?.cu
MODES='C D J I X Z L H' ROUNDS=9 bash tools/test.sh time r32 u3 ak2 src/al?.cu
python3 -B tools/plateaus.py ./al?.so >verify/plateaus-r32.log
bash tools/stamps.sh I ak0 ak2
bash tools/stamps.sh C ak0 ak2
bash tools/stamps.sh X ak2
bash tools/test.sh build r33 src/am?.cu
MODES='D J C I X H Z L' ROUNDS=9 bash tools/test.sh time r33 u3 ak2 src/am?.cu
python3 -B tools/window_cases.py ./u3.so ./ak2.so ./am?.so >verify/window.log
python3 -B tools/plateaus.py ./am?.so >verify/plateaus-r33.log
cp "$root"/tools/distribution.py tools/
python3 -B tools/distribution.py ./u3.so ./ak2.so ./am0.so ./am1.so ./am2.so >verify/distribution.jsonl
cp "$root"/src/{an,ao,ap}?.cu src/
bash tools/test.sh build r34 src/an?.cu
MODES='D J C H X I Z L' ROUNDS=9 bash tools/test.sh time r34 u3 ak2 am0 src/an?.cu
bash tools/test.sh build r35 src/ao?.cu
MODES='D J C H X I Z L F' ROUNDS=9 bash tools/test.sh time r35 u3 ak2 an2 src/ao?.cu
bash tools/test.sh build r36 src/ap?.cu
MODES='D J C H X I Z L F' ROUNDS=9 bash tools/test.sh time r36 u3 ak2 an2 ao1 src/ap?.cu
for group in an ao ap;do
    python3 -B tools/window_cases.py ./"$group"?.so >verify/window-"$group".log
    python3 -B tools/plateaus.py ./"$group"?.so >verify/plateaus-"$group".log
    python3 -B tools/repeat.py ./"$group"?.so >verify/repeat-"$group".log
done
cp "$root"/src/{aq,ar}?.cu src/
cp "$root"/tools/resources.py tools/
bash tools/test.sh build r37 src/aq?.cu
MODES='C D J I X F H' ROUNDS=9 bash tools/test.sh time r37 u3 ak2 an2 ap0 ap1 ap2 am0 src/aq?.cu
bash tools/test.sh build r38 src/ar?.cu
MODES='C D J I X F' ROUNDS=9 bash tools/test.sh time r38 ak2 an2 ap0 ap1 ap2 aq1 aq3 src/ar?.cu
for group in aq ar;do
    python3 -B tools/window_cases.py ./"$group"?.so >verify/window-"$group".log
    python3 -B tools/plateaus.py ./"$group"?.so >verify/plateaus-"$group".log
    python3 -B tools/repeat.py ./"$group"?.so >verify/repeat-"$group".log
done
python3 -B tools/resources.py r{22..38} >verify/resources.csv
cp "$root"/src/as?.cu src/
bash tools/test.sh build r39 src/as?.cu
MODES='C D J I X H F L' ROUNDS=9 bash tools/test.sh time r39 u3 ak2 ar3 src/as?.cu
python3 -B tools/resources.py r{22..39} >verify/resources.csv
python3 -B tools/window_cases.py ./as?.so >verify/window-r39.log
python3 -B tools/plateaus.py ./as?.so >verify/plateaus-r39.log
python3 -B tools/repeat.py ./as?.so >verify/repeat-r39.log
MODES='C D J' ROUNDS=31 bash tools/test.sh time pressure u3 an2 aq1 ar1
bash tools/stamps.sh C an2 aq1 ar1
bash tools/stamps.sh D ak2 an2 aq1 ar1
bash tools/stamps.sh J ak2 an2 aq1 ar1
MODES='C D J' bash tools/test.sh pmc scalar u3 an2 aq1 ar1
cp "$root"/src/at?.cu src/
bash tools/test.sh build r40 src/at?.cu
MODES='C D J I X H L F' ROUNDS=9 bash tools/test.sh time r40 u3 ak2 aq1 src/at?.cu
python3 -B tools/resources.py r{22..40} >verify/resources.csv
python3 -B tools/window_cases.py ./at?.so >verify/window-r40.log
python3 -B tools/plateaus.py ./at?.so >verify/plateaus-r40.log
python3 -B tools/repeat.py ./at?.so >verify/repeat-r40.log
python3 -B tools/distribution.py ./ak2.so ./aq1.so ./at0.so ./at1.so ./at2.so ./at3.so ./at4.so >verify/guarded.jsonl
cp "$root"/src/au?.cu src/
cp "$root"/tools/frontier.py tools/
bash tools/test.sh build r41 src/au?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier.py ./ak2.so ./au?.so >verify/frontier.log
MODES='C H D J I X Z L F' ROUNDS=9 bash tools/test.sh time r41 u3 ak2 as4 at3 src/au?.cu
python3 -B tools/resources.py r{22..41} >verify/resources.csv
python3 -B tools/window_cases.py ./au?.so >verify/window-r41.log
python3 -B tools/plateaus.py ./au?.so >verify/plateaus-r41.log
python3 -B tools/repeat.py ./au?.so >verify/repeat-r41.log
python3 -B tools/distribution.py ./ak2.so ./as4.so ./au3.so ./au4.so ./au5.so >verify/prefix.jsonl
cp "$root"/src/av?.cu src/
bash tools/test.sh build r42 src/av?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier.py ./av?.so >verify/frontier-r42.log
MODES='C H D J I X Z L F' ROUNDS=9 bash tools/test.sh time r42 u3 as4 at4 au4 au5 src/av?.cu
python3 -B tools/resources.py r{22..42} >verify/resources.csv
python3 -B tools/window_cases.py ./av?.so >verify/window-r42.log
python3 -B tools/plateaus.py ./av?.so >verify/plateaus-r42.log
python3 -B tools/repeat.py ./av?.so >verify/repeat-r42.log
mkdir -p topk-v2-select/cross/src
cp "$root"/../topk-v2-select/cross/src/b32.cu topk-v2-select/cross/src/
cp "$root"/src/aw?.cu src/
bash tools/test.sh build partner topk-v2-select/cross/src/b32.cu
bash tools/test.sh build r43 src/aw?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier.py ./aw?.so >verify/frontier-r43.log
MODES='C J D F I X H L' ROUNDS=11 bash tools/test.sh time r43 ak2 b32 au4 av1 av3 src/aw?.cu
python3 -B tools/resources.py r{22..43} >verify/resources.csv
python3 -B tools/window_cases.py ./aw?.so >verify/window-r43.log
python3 -B tools/plateaus.py ./aw?.so >verify/plateaus-r43.log
python3 -B tools/repeat.py ./aw?.so >verify/repeat-r43.log
cp "$root"/tools/frontier_extended.py tools/
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier_extended.py ./ak2.so ./b32.so ./at4.so ./as4.so ./au?.so ./av?.so ./aw?.so >verify/extended-frontier.log
python3 -B tools/distribution.py ./ak2.so ./b32.so ./av1.so ./av3.so ./aw1.so ./aw3.so >verify/granularity.jsonl
cp "$root"/src/ax?.cu src/
bash tools/test.sh build r44 src/ax?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier_extended.py ./ax?.so >verify/extended-frontier-r44.log
MODES='C D J I X F H L' ROUNDS=9 bash tools/test.sh time r44 u3 b32 av1 av3 aw1 aw3 src/ax?.cu
python3 -B tools/resources.py r{22..44} >verify/resources.csv
python3 -B tools/window_cases.py ./ax?.so >verify/window-r44.log
python3 -B tools/plateaus.py ./ax?.so >verify/plateaus-r44.log
python3 -B tools/repeat.py ./ax?.so >verify/repeat-r44.log
bash tools/stamps.sh J u3
for mode in C D J I X; do bash tools/stamps.sh "$mode" b32 aw1 av3 ax2; done
MODES='C D J' bash tools/test.sh pmc finalmetrics u3 b32 aw1 av3 ax2
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=11 bash tools/test.sh time finalist r22 q09 s66 u3 b32 av3 ax2 aw1
python3 -B tools/mixed.py ./q09.so ./u3.so ./b32.so ./av3.so ./ax2.so ./aw1.so >verify/mixed-winners.jsonl
python3 -B tools/distribution.py ./ak2.so ./b32.so ./av3.so ./ax2.so ./aw1.so >verify/edge-final.jsonl
cp "$root"/src/ay?.cu src/
cp "$root"/tools/compact_cases.py tools/
bash tools/test.sh build r45 src/ay?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier_extended.py ./ay?.so >verify/extended-frontier-r45.log
python3 -B tools/compact_cases.py ./ay?.so >verify/compact-r45.log
MODES='C H D J I X F L Z' ROUNDS=11 bash tools/test.sh time r45 u3 aw1 av3 src/ay?.cu
python3 -B tools/resources.py r{22..45} partner >verify/resources.csv
python3 -B tools/window_cases.py ./ay?.so >verify/window-r45.log
python3 -B tools/plateaus.py ./ay?.so >verify/plateaus-r45.log
python3 -B tools/repeat.py ./ay?.so >verify/repeat-r45.log
cp "$root"/tools/inspect_routes.py tools/
mkdir -p routes
python3 -B tools/inspect_routes.py >routes/host.cu
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC routes/host.cu -o routes/inspect >routes/host.build 2>&1
sha256sum routes/host.cu routes/inspect tools/inspect_routes.py src/aw1.cu >routes/build.sha256
libs=(./u3.so ./b32.so ./av1.so ./aw1.so ./av3.so ./ax2.so ./ay0.so ./ay2.so ./ay4.so)
sha256sum "${libs[@]}" >routes/libs.sha256
for m in C H D J I X F; do
    hy-smi -d "$DEVICE" |tee -a routes/status.log |awk -v d="$DEVICE" '$1==d&&$6=="0%"&&$7+0==0{ok=1} END{exit !ok}'
    routes/inspect "$m" pmc "${libs[@]}" >"routes/$m.log"
done
cp "$root"/tools/probe_cases.py tools/
cp "$root"/src/az?.cu src/
bash tools/test.sh build r46 src/az?.cu
PYTHONPATH=$PWD/acceptance python3 -B tools/frontier_extended.py ./az?.so >verify/extended-frontier-r46.log
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./az?.so >verify/probe-r46.log
MODES='D J C F I X H M' ROUNDS=11 bash tools/test.sh time r46 aw1 av3 ax2 src/az?.cu
python3 -B tools/resources.py r{22..46} partner >verify/resources.csv
python3 -B tools/window_cases.py ./az?.so >verify/window-r46.log
python3 -B tools/plateaus.py ./az?.so >verify/plateaus-r46.log
python3 -B tools/repeat.py ./az?.so >verify/repeat-r46.log
python3 -B tools/distribution.py ./ak2.so ./aw1.so ./av3.so ./ax2.so ./az2.so ./az3.so >verify/edge-probe.jsonl
MODES='A O C F J' ROUNDS=41 bash tools/test.sh time recheck s66 u3 b32 av3 aw1
bash tools/stamps.sh C ay0 ay1 ay2 ay3 ay4
bash tools/stamps.sh D ay3 ay4 az2 az3
bash tools/stamps.sh J ay3 ay4 az2 az3
bash tools/profile.sh p7 aw1 ay0 ay1 ay2 ay3 ay4
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=11 bash tools/test.sh time compact q09 u3 b32 aw1 ay1 ay4 ay3
python3 -B tools/mixed.py ./q09.so ./u3.so ./aw1.so ./ay1.so ./ay4.so ./ay3.so >verify/mixed-compact.jsonl
cp "$root"/tools/residual.py tools/
python3 -B tools/residual.py ./aw1.so ./ay0.so ./ay1.so ./ay2.so ./ay4.so ./ay3.so >verify/residual.jsonl
cp "$root"/tools/validate_batch.py tools/
cp "$root"/src/ba?.cu src/
bash tools/test.sh build r47 src/ba?.cu
python3 -B tools/validate_batch.py r47 ./ba?.so
MODES='C H L D J F I X Z' ROUNDS=11 bash tools/test.sh time r47 aw1 ay2 ay3 ay4 src/ba?.cu
python3 -B tools/resources.py r{22..47} partner >verify/resources.csv
cp "$root"/src/bb?.cu src/
bash tools/test.sh build r48 src/bb?.cu
python3 -B tools/validate_batch.py r48 ./bb?.so
MODES='C H L D J F I X Z' ROUNDS=11 bash tools/test.sh time r48 aw1 ay2 ay3 src/bb?.cu
python3 -B tools/resources.py r{22..48} partner >verify/resources.csv
bash tools/stamps.sh C bb0 bb1 bb2 bb3
bash tools/profile.sh p8 ay2 ay3 bb0 bb1 bb2 bb3
python3 -B tools/residual.py ./aw1.so ./ay2.so ./ay3.so ./bb0.so ./bb1.so ./bb2.so ./bb3.so >verify/residual-sample.jsonl
cp "$root"/src/bc?.cu src/
bash tools/test.sh build r49 src/bc?.cu
python3 -B tools/validate_batch.py r49 ./bc?.so
MODES='C H L D J F I X Z' ROUNDS=11 bash tools/test.sh time r49 aw1 ay3 bb2 bb3 src/bc?.cu
python3 -B tools/resources.py r{22..49} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ay3.so ./bb2.so ./bb3.so ./bc?.so >verify/residual-guard.jsonl
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./u3.so ./aw1.so ./ay3.so ./bc2.so ./bc4.so >verify/mixed-guard.jsonl
MODES='C H L D J' ROUNDS=41 bash tools/test.sh time tilerepeat aw1 ay2 ay3 ba2 ba3 bb1 bb2 bc2 bc4
bash tools/stamps.sh C ba2 ba3 bc2 bc4
cp "$root"/src/bd?.cu src/
bash tools/test.sh build r50 src/bd?.cu
python3 -B tools/validate_batch.py r50 ./bd?.so
MODES='C H F L D J X I Z P Q W' ROUNDS=11 bash tools/test.sh time r50 u3 aw1 ay3 src/bd?.cu
python3 -B tools/resources.py r{22..50} partner >verify/resources.csv
bash tools/stamps.sh C bd0 bd1 bd2 bd3
bash tools/profile.sh p9 ay3 bd0 bd1 bd2 bd3
MODES='C H L D J F I X Z' ROUNDS=31 bash tools/test.sh time guardrepeat aw1 ay3 bb2 bb3 src/bc?.cu
bash tools/stamps.sh C bc0 bc1 bc3
cp "$root"/tools/{mixed_routes.py,balanced.py} tools/
python3 -B tools/mixed_routes.py >verify/mixed-routes.jsonl
mkdir -p schedule/rotated
python3 -B tools/balanced.py >schedule/driver.cu
hipcc -std=c++20 -O3 --offload-arch=gfx938 -fPIC schedule/driver.cu -o schedule/bench >schedule/driver.build 2>&1
sha256sum tools/balanced.py src/ay3.cu schedule/driver.cu schedule/bench >schedule/rotated/driver.sha256
(
names=(aw1 ay2 ay3 ay4 ba2 ba3 bb2 bc0 bc2 bc4 bd1 bd2)
cp -r tools schedule/
cd schedule
for n in "${names[@]}";do ln -sf "../$n.so" "$n.so";done
sha256sum *.so >rotated/libs.sha256
MODES='C H L D J X' ROUNDS=48 bash tools/test.sh time rotated "${names[@]}"
)
cp -r schedule/rotated .
bash tools/stamps.sh L ay3 bd1 bd2
bash tools/stamps.sh J bd1 bd2
MODES='L J' bash tools/test.sh pmc longmetrics ay3 bd1 bd2
cp "$root"/src/be?.cu src/
bash tools/test.sh build r51 src/be?.cu
python3 -B tools/validate_batch.py r51 ./be?.so
MODES='L J C H X I F D Z P' ROUNDS=13 bash tools/test.sh time r51 ay3 bd2 src/be?.cu
python3 -B tools/resources.py r{22..51} partner >verify/resources.csv
bash tools/stamps.sh L be0 be2
bash tools/stamps.sh J be0 be2
bash tools/stamps.sh C be0 be2
MODES='L J' bash tools/test.sh pmc gatemetrics ay3 be0 be2
cp "$root"/tools/{sweep.py,sweep.sh} tools/
bash tools/sweep.sh wide ay3 bd2 be0 be2
cp "$root"/src/bf?.cu src/
bash tools/test.sh build r52 src/bf?.cu
python3 -B tools/validate_batch.py r52 ./bf?.so
MODES='L C H J D X F I Z' ROUNDS=13 bash tools/test.sh time r52 ay3 bd2 be0 src/bf?.cu
python3 -B tools/resources.py r{22..52} partner >verify/resources.csv
bash tools/stamps.sh C bf0 bf1 bf2 bf3
bash tools/stamps.sh L bf1 bf2
bash tools/stamps.sh J bf1 bf2
bash tools/profile.sh p10 ay3 bd2 bf0 bf1 bf2 bf3
cp "$root"/src/bg?.cu src/
bash tools/test.sh build r53 src/bg?.cu
python3 -B tools/validate_batch.py r53 ./bg?.so
MODES='C H L J X F D I Z P Q W' ROUNDS=13 bash tools/test.sh time r53 ay3 bd2 be0 bf1 bf2 src/bg?.cu
python3 -B tools/resources.py r{22..53} partner >verify/resources.csv
cp "$root"/tools/{scale.py,scale.sh} tools/
bash tools/scale.sh gridscan ay3 bd2 be0 bf1 bf2 bg0 bg1 bg2
cp "$root"/src/bh?.cu src/
bash tools/test.sh build r54 src/bh?.cu
python3 -B tools/validate_batch.py r54 ./bh?.so
MODES='C H L J X D F P I Z Q W' ROUNDS=13 bash tools/test.sh time r54 ay3 bf2 bg0 bg1 bg2 src/bh?.cu
python3 -B tools/resources.py r{22..54} partner >verify/resources.csv
bash tools/stamps.sh C bg0 bg1 bg2
bash tools/stamps.sh L bg0 bg1 bg2
bash tools/stamps.sh J bg0 bg1 bg2
bash tools/profile.sh p11 ay3 bf2 bg0 bg1 bg2
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=13 bash tools/test.sh time grouped q09 u3 b32 aw1 ay3 ay4 bf2 bg0 bg1
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./ay3.so ./bf2.so ./bg0.so ./bg1.so >verify/mixed-grouped.jsonl
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=13 bash tools/test.sh time prefetch q09 u3 b32 aw1 ay3 ay4 bg1 bh0
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./ay3.so ./bg1.so ./bh0.so >verify/mixed-prefetch.jsonl
bash tools/stamps.sh C bh0
bash tools/stamps.sh L bh0
bash tools/stamps.sh J bh0
cp "$root"/src/bi?.cu src/
cp "$root"/tools/anchor_cases.py tools/
bash tools/test.sh build r55 src/bi?.cu
python3 -B tools/validate_batch.py r55 ./bi?.so
python3 -B tools/anchor_cases.py bi0 bi1 bi2 bi3 >verify/anchor-r55.jsonl
MODES='C H L J X D F Z P I' ROUNDS=13 bash tools/test.sh time r55 ay3 bg1 bh0 src/bi?.cu
python3 -B tools/resources.py r{22..55} partner >verify/resources.csv
bash tools/sweep.sh anchorwide bg1 bh0 bi0 bi1 bi2 bi3
cp "$root"/src/bj?.cu src/
cp "$root"/tools/cache_rank_test.{sh,cu} tools/
bash tools/test.sh build r56 src/bj?.cu
bash tools/cache_rank_test.sh build
bash tools/cache_rank_test.sh run
python3 -B tools/validate_batch.py r56 ./bj?.so
MODES='C H L D J F X I Z' ROUNDS=17 bash tools/test.sh time r56 ay3 bg1 bh0 src/bj?.cu
python3 -B tools/resources.py r{22..56} partner >verify/resources.csv
bash tools/stamps.sh C bj0 bj1 bj2 bj3 bj4
bash tools/profile.sh p12 bh0 bj0 bj1 bj2 bj3 bj4
cp "$root"/src/bk?.cu src/
bash tools/test.sh build r57 src/bk?.cu
python3 -B tools/validate_batch.py r57 ./bk?.so
MODES='A O R T C H L J X F D Z' ROUNDS=17 bash tools/test.sh time r57 b32 ay3 bg1 bh0 src/bk?.cu
python3 -B tools/resources.py r{22..57} partner >verify/resources.csv
cp "$root"/src/bl?.cu src/
bash tools/test.sh build r58 src/bl?.cu
python3 -B tools/validate_batch.py r58 ./bl?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./bl?.so >verify/probe-r58.log
MODES='D J C H L I X F Z A O' ROUNDS=13 bash tools/test.sh time r58 ay3 ay4 az3 bg1 bh0 src/bl?.cu
python3 -B tools/resources.py r{22..58} partner >verify/resources.csv
cp "$root"/tools/sparse_stamps.sh tools/
bash tools/sparse_stamps.sh 1024 bg1 bh0 bi0 bi2
bash tools/sparse_stamps.sh 256 bg1 bi2
cp "$root"/src/bm?.cu src/
cp "$root"/tools/list_cases.py tools/
bash tools/test.sh build r59 src/bm?.cu
python3 -B tools/validate_batch.py r59 ./bm?.so
cp "$root"/tools/check_tail.py tools/
python3 -B tools/check_tail.py bi2 bm0 bm1 bm2 >verify/tail-r59.jsonl
python3 -B tools/list_cases.py bm0 bm1 bm2 >verify/list-r59.jsonl
MODES='C H L J X D F I' ROUNDS=13 bash tools/test.sh time r59 bh0 bi2 src/bm?.cu
python3 -B tools/resources.py r{22..59} partner >verify/resources.csv
bash tools/sweep.sh listwide bg1 bh0 bi2 bm0 bm1 bm2
cp "$root"/src/bn?.cu src/
bash tools/test.sh build r60 src/bn?.cu
python3 -B tools/validate_batch.py r60 ./bn?.so
MODES='A O R T C H L J X D F I P Z' ROUNDS=15 bash tools/test.sh time r60 ay3 bh0 bj2 bk1 src/bn?.cu
python3 -B tools/resources.py r{22..60} partner >verify/resources.csv
bash tools/stamps.sh A bh0 bk1 bj2 bn1
bash tools/stamps.sh O bh0 bk1 bn1
bash tools/stamps.sh C bk1 bn1
MODES='A O' bash tools/test.sh pmc shortmetrics bh0 bk0 bk1 bk2 bj2 bn1
cp "$root"/src/bo?.cu src/
bash tools/test.sh build r61 src/bo?.cu
python3 -B tools/validate_batch.py r61 ./bo?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./bo?.so >verify/probe-r61.log
MODES='D J C H L I X F Z A O' ROUNDS=13 bash tools/test.sh time r61 ay4 az3 bh0 bl0 bn1 src/bo?.cu
python3 -B tools/resources.py r{22..61} partner >verify/resources.csv
cp "$root"/src/bp?.cu src/
bash tools/test.sh build r62 src/bp?.cu
python3 -B tools/validate_batch.py r62 ./bp?.so
MODES='F C J D H L X I Z A O' ROUNDS=13 bash tools/test.sh time r62 bh0 bl0 bn1 bo0 src/bp?.cu
python3 -B tools/resources.py r{22..62} partner >verify/resources.csv
cp "$root"/src/bq?.cu src/
cp "$root"/tools/sparse_routes.py tools/
bash tools/test.sh build r63 src/bq?.cu
python3 -B tools/validate_batch.py r63 ./bq?.so
python3 -B tools/check_tail.py bq0 bq1 bq2 bq3 bq4 bq5 >verify/tail-r63.jsonl
python3 -B tools/list_cases.py bq0 bq1 bq2 bq3 bq4 bq5 >verify/list-r63.jsonl
python3 -B tools/sparse_routes.py bi2 bm1 bq1 bq4 bq5 >verify/sparse-routes.jsonl
MODES='J D C H L X F I A O' ROUNDS=13 bash tools/test.sh time r63 bh0 bi2 bm1 src/bq?.cu
python3 -B tools/resources.py r{22..63} partner >verify/resources.csv
bash tools/sweep.sh gatedwide bg1 bm1 bq0 bq1 bq2 bq3 bq4 bq5
bash tools/stamps.sh C bn4 bl0 bo0 bp0
bash tools/stamps.sh J bl0 bo0 bp0
bash tools/stamps.sh L bn1 bn4
bash tools/profile.sh p13 bh0 bn1 bn4 bl0 bp0 bo0 bp3
MODES='F J' bash tools/test.sh pmc spillmetrics bh0 bl0 bp0 bo0 bp3
bash tools/sparse_stamps.sh 1024 bm1 bq1 bq4
mkdir -p finalgrid/assembly
cp -r tools finalgrid/
cp schedule/bench finalgrid/
cp schedule/rotated/driver.sha256 finalgrid/assembly/
(
cd finalgrid
names=(q09 u3 b32 aw1 ay3 ay4 bh0 bn1 bn4 bl0)
for n in "${names[@]}";do ln -sf "../$n.so" "$n.so";done
sha256sum *.so >assembly/libs.sha256
MODES='C A O R T F S M P Q W U N K V Y X I D J Z H L' ROUNDS=20 bash tools/test.sh time assembly "${names[@]}"
)
cp -r finalgrid/assembly .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./ay3.so ./bh0.so ./bn1.so ./bn4.so ./bl0.so >verify/mixed-assembly.jsonl
cp "$root"/src/br?.cu src/
bash tools/test.sh build r64 src/br?.cu
python3 -B tools/validate_batch.py r64 ./br?.so
MODES='C H L D J F X I Z' ROUNDS=17 bash tools/test.sh time r64 bh0 bn1 bn4 src/br?.cu
python3 -B tools/resources.py r{22..64} partner >verify/resources.csv
bash tools/stamps.sh C bp1 bo2 bp3 bp4 br0 br1 br3 br4
bash tools/stamps.sh J bp1 bo2 bp3 bp4
bash tools/profile.sh p14 bp1 bp2 bp4 bp5 bo2 br0 br1 br3 br4
cp "$root"/src/bs?.cu src/
bash tools/test.sh build r65 src/bs?.cu
python3 -B tools/validate_batch.py r65 ./bs?.so
MODES='C H L X I F D J Z' ROUNDS=17 bash tools/test.sh time r65 bn1 bn4 br0 src/bs?.cu
python3 -B tools/resources.py r{22..65} partner >verify/resources.csv
bash tools/stamps.sh C bs0 bs1 bs2 bs3 bs4
bash tools/profile.sh p15 bn1 bn4 bs0 bs1 bs2 bs3 bs4
cp "$root"/src/bt?.cu src/
bash tools/test.sh build r66 src/bt?.cu
python3 -B tools/validate_batch.py r66 ./bt?.so
python3 -B tools/check_tail.py bt0 bt1 bt2 bt3 bt4 bt5 >verify/tail-r66.jsonl
python3 -B tools/list_cases.py bt0 bt1 bt2 bt3 bt4 bt5 >verify/list-r66.jsonl
python3 -B tools/sparse_routes.py bq4 bt0 bt1 bt2 bt3 bt4 bt5 >verify/routes-r66.jsonl
MODES='J D C H L X F I A O' ROUNDS=13 bash tools/test.sh time r66 bn1 bq1 bq4 src/bt?.cu
python3 -B tools/resources.py r{22..66} partner >verify/resources.csv
bash tools/sweep.sh pairwide bg1 bq4 bt0 bt1 bt2 bt3 bt4 bt5
bash tools/sparse_stamps.sh 1024 bt0 bt1 bt2
mkdir -p mirrored/twins
cp -r tools mirrored/
cp schedule/bench mirrored/
cp schedule/rotated/driver.sha256 mirrored/twins/
(
cd mirrored
names=(bn4 twin1 bh0 ay3 twin4 bn1 br1 br4)
for n in "${names[@]}";do cp "../${n/twin/bn}.so" "$n.so";done
sha256sum *.so >twins/libs.sha256
MODES='Q F M S P W C H A D' ROUNDS=48 bash tools/test.sh time twins "${names[@]}"
)
cp -r mirrored/twins .
cp "$root"/src/bu?.cu src/
bash tools/test.sh build r67 src/bu?.cu
python3 -B tools/validate_batch.py r67 ./bu?.so
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r67 bn4 br1 br2 src/bu?.cu
python3 -B tools/resources.py r{22..67} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bn4.so ./br2.so ./bu0.so ./bu1.so ./bu3.so ./bu4.so ./bu5.so ./bu2.so >verify/residual-window.jsonl
bash tools/stamps.sh C br2 br5 bu0 bu1 bu2 bu3 bu5
bash tools/profile.sh p16 bn4 br2 br5 bu0 bu1 bu2 bu3 bu5
bash tools/stamps.sh F bh0 bn1 bn4
bash tools/stamps.sh M bh0 bn1 bn4
bash tools/stamps.sh Q bh0 bn1 bn4
cp "$root"/tools/{wave_counts.sh,check_align.py,phase_cases.py} tools/
bash tools/wave_counts.sh
cp "$root"/src/bv?.cu src/
bash tools/test.sh build r68 src/bv?.cu
python3 -B tools/validate_batch.py r68 ./bv?.so
python3 -B tools/check_align.py bn4 bs3 bv0 bv1 bv2 bv3 bv4 bv5 bv6 >verify/align-r68.jsonl
MODES='C H L D J X F I Z Q M' ROUNDS=17 bash tools/test.sh time r68 bn4 br2 bs3 src/bv?.cu
python3 -B tools/resources.py r{22..68} partner >verify/resources.csv
bash tools/stamps.sh C bv0 bv1 bv2 bv3 bv4 bv5 bv6
bash tools/profile.sh p17 bn4 bs3 bv0 bv1 bv2 bv3 bv4 bv5 bv6
python3 -B tools/phase_cases.py bq4 bt0 bt1 bt2 bt5 >verify/phase.jsonl
mkdir -p emitgrid/scatter
cp -r tools emitgrid/
cp schedule/bench emitgrid/
cp schedule/rotated/driver.sha256 emitgrid/scatter/
(
cd emitgrid
names=(q09 ay3 bh0 bn4 br2 bs1 bs3 bv0 bv1 bv2 bv3 bv4)
for n in "${names[@]}";do ln -sf "../$n.so" "$n.so";done
sha256sum *.so >scatter/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time scatter "${names[@]}"
)
cp -r emitgrid/scatter .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./ay3.so ./bn4.so ./br2.so ./bs1.so ./bs3.so ./bv1.so ./bv2.so >verify/mixed-scatter.jsonl
cp "$root"/src/bw?.cu src/
bash tools/test.sh build r69 src/bw?.cu
python3 -B tools/validate_batch.py r69 ./bw?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./bw?.so >verify/probe-r69.log
MODES='D J C H L X F I Z Q' ROUNDS=17 bash tools/test.sh time r69 bn4 bo2 bs3 src/bw?.cu
python3 -B tools/resources.py r{22..69} partner >verify/resources.csv
bash tools/stamps.sh D bn4 bo2 bs3 bw0 bw1 bw2 bw3 bw4 bw5
bash tools/stamps.sh J bn4 bs3 bw0 bw1 bw2 bw3 bw4 bw5
bash tools/stamps.sh C bw0 bw1 bw2 bw3 bw4 bw5
MODES='D J' bash tools/test.sh pmc longout bn4 bo2 bs3 bw0 bw1 bw2 bw3 bw4 bw5
cp "$root"/src/bx?.cu src/
cp "$root"/tools/phase_timing.py tools/
bash tools/test.sh build r70 src/bx?.cu
python3 -B tools/validate_batch.py r70 ./bx?.so
python3 -B tools/check_tail.py bx0 bx1 bx2 bx3 >verify/tail-r70.jsonl
python3 -B tools/list_cases.py bx0 bx1 bx2 bx3 >verify/list-r70.jsonl
python3 -B tools/phase_timing.py bt0 bt2 bx0 bx1 bx2 bx3 >verify/frequency.jsonl
MODES='J D C H L X F I A O' ROUNDS=13 bash tools/test.sh time r70 bn4 bt0 bt2 src/bx?.cu
python3 -B tools/resources.py r{22..70} partner >verify/resources.csv
bash tools/sweep.sh frequencywide bg1 bt2 bx0 bx1 bx2 bx3
cp "$root"/src/by?.cu src/
(cd "$root" && python3 -B tools/edge_driver.py) >edge4.py
bash tools/test.sh build r71 src/by?.cu
python3 -B tools/validate_batch.py r71 ./by?.so
sha256sum edge4.py acceptance/check_outputs.py >verify/edge4.sha256
PYTHONPATH="$PWD/acceptance" python3 -B edge4.py >verify/edge4.log
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r71 bn4 bs3 src/by?.cu
python3 -B tools/resources.py r{22..71} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bn4.so ./bs3.so ./by0.so ./by1.so ./by2.so ./by3.so ./by4.so ./by6.so ./by5.so >verify/residual-spread.jsonl
bash tools/stamps.sh C by0 by1 by2 by3 by4 by5 by6
bash tools/profile.sh p18 bn4 bs3 by0 by1 by2 by3 by4 by5 by6
cp "$root"/src/bz?.cu src/
bash tools/test.sh build r72 src/bz?.cu
python3 -B tools/validate_batch.py r72 ./bz?.so
python3 -B tools/check_align.py bs3 bu1 bz0 bz1 bz2 bz3 bz4 bz5 bz6 >verify/align-r72.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r72 bn4 bs3 bu1 src/bz?.cu
python3 -B tools/resources.py r{22..72} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bn4.so ./bs3.so ./bu1.so ./bz0.so ./bz2.so ./bz3.so ./bz4.so ./bz5.so ./bz6.so ./bz1.so >verify/residual-both.jsonl
bash tools/stamps.sh C bz0 bz1 bz2 bz3 bz4 bz5 bz6
bash tools/profile.sh p19 bs3 bu1 bz0 bz1 bz2 bz3 bz4 bz5 bz6
cp "$root"/src/ca?.cu src/
bash tools/test.sh build r73 src/ca?.cu
python3 -B tools/validate_batch.py r73 ./ca?.so
python3 -B tools/check_align.py bs3 bv0 bv1 ca0 ca1 ca2 ca3 ca4 ca5 >verify/align-r73.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r73 bn4 bs3 bv0 bv1 src/ca?.cu
python3 -B tools/resources.py r{22..73} partner >verify/resources.csv
bash tools/stamps.sh C ca0 ca1 ca2 ca3 ca4 ca5
bash tools/profile.sh p20 bs3 bv0 bv1 ca0 ca1 ca2 ca3 ca4 ca5
cp "$root"/src/cb?.cu src/
bash tools/test.sh build r74 src/cb?.cu
python3 -B tools/validate_batch.py r74 ./cb?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./cb?.so >verify/probe-r74.log
MODES='D J C H L X F I Z Q' ROUNDS=17 bash tools/test.sh time r74 bs3 bo2 bw1 bw2 src/cb?.cu
python3 -B tools/resources.py r{22..74} partner >verify/resources.csv
bash tools/stamps.sh D cb0 cb1 cb2 cb3 cb4 cb5 cb6
bash tools/stamps.sh J cb0 cb1 cb2 cb3 cb4 cb5 cb6
MODES='D J' bash tools/test.sh pmc ldsout bw2 src/cb?.cu
cp "$root"/src/cc?.cu src/
bash tools/test.sh build r75 src/cc?.cu
python3 -B tools/validate_batch.py r75 ./cc?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./cc?.so >verify/probe-r75.log
MODES='D J C H L X F I Z Q' ROUNDS=19 bash tools/test.sh time r75 bs3 bw2 bw3 src/cc?.cu
python3 -B tools/resources.py r{22..75} partner >verify/resources.csv
bash tools/stamps.sh D cc0 cc1 cc2 cc3 cc4 cc5 cc6
bash tools/stamps.sh J cc0 cc1 cc2 cc3 cc4 cc5 cc6
MODES='D J' bash tools/test.sh pmc dppout bs3 bw2 bw3 src/cc?.cu
cp "$root"/src/cd?.cu src/
bash tools/test.sh build r76 src/cd?.cu
python3 -B tools/validate_batch.py r76 ./cd?.so
python3 -B tools/check_tail.py cd0 cd1 cd2 cd3 >verify/tail-r76.jsonl
python3 -B tools/list_cases.py cd0 cd1 cd2 cd3 >verify/list-r76.jsonl
python3 -B tools/phase_timing.py bt2 bx1 cd0 cd1 cd2 cd3 >verify/conditional.jsonl
MODES='J D C H L X F I A O' ROUNDS=13 bash tools/test.sh time r76 bn4 bt2 bx1 src/cd?.cu
python3 -B tools/resources.py r{22..76} partner >verify/resources.csv
bash tools/sweep.sh condwide bt2 bx1 cd0 cd1 cd2 cd3
cp "$root"/tools/slot_cases.py tools/
python3 -B tools/slot_cases.py bw2 cb0 cb1 cb2 cb3 cb4 cb5 cb6 >verify/slots.jsonl
cp "$root"/src/ce?.cu src/
bash tools/test.sh build r77 src/ce?.cu
python3 -B tools/validate_batch.py r77 ./ce?.so
python3 -B tools/check_align.py bs3 bv0 bv4 ce0 ce1 ce2 ce3 ce4 ce5 >verify/align-r77.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r77 bn4 bs3 bv0 bv4 src/ce?.cu
python3 -B tools/resources.py r{22..77} partner >verify/resources.csv
bash tools/stamps.sh C ce0 ce1 ce2 ce3 ce4 ce5
bash tools/profile.sh p21 bs3 bv0 bv4 ce0 ce1 ce2 ce3 ce4 ce5
mkdir -p packgrid/packing
cp -r tools packgrid/
cp schedule/bench packgrid/
cp schedule/rotated/driver.sha256 packgrid/packing/
(
cd packgrid
names=(q09 bn4 bs3 bv0 bv2 by5 bu1 bz1 bz2 bz4 ce0 ce4)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum *.so >packing/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time packing "${names[@]}"
)
cp -r packgrid/packing .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./bv0.so ./by5.so ./bu1.so ./bz1.so ./bz2.so ./bz4.so >verify/mixed-packing.jsonl
cp "$root"/src/cf?.cu src/
bash tools/test.sh build r78 src/cf?.cu
python3 -B tools/validate_batch.py r78 ./cf?.so
python3 -B tools/check_align.py bs3 bz2 cf0 cf1 cf2 cf3 cf4 cf5 cf6 >verify/align-r78.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r78 bn4 bs3 bz2 src/cf?.cu
python3 -B tools/resources.py r{22..78} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bn4.so ./bs3.so ./bz2.so ./cf0.so ./cf2.so ./cf3.so ./cf4.so ./cf5.so ./cf6.so ./cf1.so >verify/residual-bands.jsonl
bash tools/stamps.sh C cf0 cf1 cf2 cf3 cf4 cf5 cf6
bash tools/profile.sh p22 bs3 bz2 cf0 cf1 cf2 cf3 cf4 cf5 cf6
cp "$root"/src/cg?.cu src/
bash tools/test.sh build r79 src/cg?.cu
python3 -B tools/validate_batch.py r79 ./cg?.so
python3 -B tools/check_align.py bs3 ca5 bz2 bz4 cf0 cg0 cg1 cg2 cg3 cg4 cg5 cg6 >verify/align-r79.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r79 bs3 ca5 bz2 bz4 cf0 src/cg?.cu
python3 -B tools/resources.py r{22..79} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./ca5.so ./bz2.so ./bz4.so ./cf0.so ./cg0.so ./cg2.so ./cg3.so ./cg4.so ./cg5.so ./cg6.so ./cg1.so >verify/residual-vector.jsonl
bash tools/stamps.sh C cg0 cg1 cg2 cg3 cg4 cg5 cg6
bash tools/profile.sh p23 bs3 ca5 bz2 bz4 cf0 cg0 cg1 cg2 cg3 cg4 cg5 cg6
cp "$root"/src/ch?.cu src/
bash tools/test.sh build r80 src/ch?.cu
python3 -B tools/validate_batch.py r80 ./ch?.so
python3 -B tools/check_align.py bs3 bz2 ch0 ch1 ch2 ch3 ch4 ch5 ch6 >verify/align-r80.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r80 bn4 bs3 bz2 src/ch?.cu
python3 -B tools/resources.py r{22..80} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bn4.so ./bs3.so ./bz2.so ./ch0.so ./ch2.so ./ch3.so ./ch4.so ./ch5.so ./ch6.so ./ch1.so >verify/residual-popular.jsonl
bash tools/stamps.sh C ch0 ch1 ch2 ch3 ch4 ch5 ch6
bash tools/profile.sh p24 bs3 bz2 ch0 ch1 ch2 ch3 ch4 ch5 ch6
cp "$root"/tools/hot.sh tools/
python3 -B "$root"/tools/hot_build.py
bash tools/hot.sh
cp "$root"/src/ci?.cu src/
bash tools/test.sh build r81 src/ci?.cu
python3 -B tools/validate_batch.py r81 ./ci?.so
python3 -B tools/check_align.py bs3 bv0 ca5 cc1 cc3 ci0 ci1 ci2 ci3 ci4 ci5 >verify/align-r81.jsonl
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./ci?.so >verify/probe-r81.log
MODES='D J C H L X F I Z Q' ROUNDS=17 bash tools/test.sh time r81 bs3 bv0 ca5 cc1 cc3 src/ci?.cu
python3 -B tools/resources.py r{22..81} partner >verify/resources.csv
bash tools/stamps.sh C cc1 cc3 ci0 ci1 ci2 ci3 ci4 ci5
bash tools/stamps.sh D ci0 ci2 ci5
bash tools/stamps.sh J ci0 ci2 ci5
bash tools/profile.sh p25 bs3 bv0 ca5 cc1 cc3 ci0 ci1 ci2 ci3 ci4 ci5
mkdir -p gengrid/general
cp -r tools gengrid/
cp schedule/bench gengrid/
cp schedule/rotated/driver.sha256 gengrid/general/
(
cd gengrid
names=(q09 bn4 bs3 bw3 cc1 cc3 cc5 bv0 ca5 ci0 ci2 ci5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum *.so >general/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time general "${names[@]}"
)
cp -r gengrid/general .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./bw3.so ./cc1.so ./cc3.so ./bv0.so ./ca5.so ./ci2.so >verify/mixed-general.jsonl
cp "$root"/src/cj?.cu src/
bash tools/test.sh build r82 src/cj?.cu
python3 -B tools/validate_batch.py r82 ./cj?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./cj?.so >verify/probe-r82.log
MODES='D J C H L X F I Z Q' ROUNDS=17 bash tools/test.sh time r82 bs3 cc3 bw2 src/cj?.cu
python3 -B tools/resources.py r{22..82} partner >verify/resources.csv
bash tools/stamps.sh C cj0 cj1 cj2 cj3
bash tools/stamps.sh D cj0 cj1 cj2 cj3
bash tools/stamps.sh J cj0 cj1 cj2 cj3
MODES='D J C' bash tools/test.sh pmc speculate bs3 cc3 bw2 src/cj?.cu
cp "$root"/src/ck?.cu src/
bash tools/test.sh build r83 src/ck?.cu
python3 -B tools/validate_batch.py r83 ./ck?.so
python3 -B tools/check_align.py bs3 cc3 ci0 ck0 ck1 ck2 ck3 ck4 ck5 >verify/align-r83.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r83 bs3 cc3 ci0 src/ck?.cu
python3 -B tools/resources.py r{22..83} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./cc3.so ./ci0.so ./ck0.so ./ck1.so ./ck2.so ./ck3.so ./ck4.so ./ck5.so >verify/residual-partial.jsonl
bash tools/stamps.sh C ck0 ck1 ck2 ck3 ck4 ck5
bash tools/profile.sh p26 bs3 cc3 ci0 ck0 ck1 ck2 ck3 ck4 ck5
cp "$root"/src/cl?.cu src/
cp "$root"/tools/{outside_cases.py,outside.sh} tools/
bash tools/test.sh build r84 src/cl?.cu
python3 -B tools/validate_batch.py r84 ./cl?.so
python3 -B tools/check_align.py bs3 cc3 ci0 cl0 cl1 cl2 cl3 cl4 cl5 >verify/align-r84.jsonl
python3 -B tools/outside_cases.py bs3 cc3 ci0 cl0 cl1 cl2 cl3 cl4 cl5 >verify/outside-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r84 bs3 cc3 ci0 src/cl?.cu
python3 -B tools/resources.py r{22..84} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./cc3.so ./ci0.so ./cl0.so ./cl1.so ./cl2.so ./cl3.so ./cl4.so ./cl5.so >verify/residual-outside.jsonl
bash tools/stamps.sh C cl0 cl1 cl2 cl3 cl4 cl5
bash tools/profile.sh p27 bs3 cc3 ci0 cl0 cl1 cl2 cl3 cl4 cl5
bash tools/outside.sh
cp "$root"/src/cm?.cu src/
cp "$root"/tools/direct.sh tools/
bash tools/test.sh build r85 src/cm?.cu
python3 -B tools/validate_batch.py r85 ./cm?.so
python3 -B tools/check_align.py bs3 cc3 ci0 cm0 cm1 cm2 cm3 cm4 cm5 >verify/align-r85.jsonl
python3 -B tools/outside_cases.py bs3 cc3 ci0 cm0 cm1 cm2 cm3 cm4 cm5 >verify/direct-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r85 bs3 cc3 ci0 src/cm?.cu
python3 -B tools/resources.py r{22..85} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./cc3.so ./ci0.so ./cm0.so ./cm1.so ./cm2.so ./cm3.so ./cm4.so ./cm5.so >verify/residual-direct.jsonl
bash tools/stamps.sh C cm0 cm1 cm2 cm3 cm4 cm5
bash tools/profile.sh p28 bs3 cc3 ci0 cm0 cm1 cm2 cm3 cm4 cm5
bash tools/direct.sh
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./cc3.so ./ci2.so ./ci0.so >verify/mixed-issue.jsonl
mkdir -p duplicates/mirrors
cp -r tools duplicates/
cp schedule/bench duplicates/
cp schedule/rotated/driver.sha256 duplicates/mirrors/
(
cd duplicates
names=(bs3 ci0 altcc3 altci2 altci0 altbs3 ci2 cc3)
for n in "${names[@]}";do cp "../${n#alt}.so" "$n.so";done
sha256sum *.so >mirrors/libs.sha256
MODES='P W C H D J Z F A Q' ROUNDS=48 bash tools/test.sh time mirrors "${names[@]}"
)
cp -r duplicates/mirrors .
cp "$root"/src/cn?.cu src/
cp "$root"/tools/early_cases.py tools/
bash tools/test.sh build r86 src/cn?.cu
python3 -B tools/validate_batch.py r86 ./cn?.so
python3 -B tools/check_align.py bs3 cc3 ci0 cn0 cn1 cn2 cn3 cn4 cn5 >verify/align-r86.jsonl
python3 -B tools/early_cases.py cn0 cn1 cn2 cn3 cn4 cn5 >verify/early-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r86 bs3 cc3 ci0 src/cn?.cu
python3 -B tools/resources.py r{22..86} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./cc3.so ./ci0.so ./cn0.so ./cn1.so ./cn2.so ./cn3.so ./cn4.so ./cn5.so >verify/residual-early.jsonl
bash tools/stamps.sh C cn0 cn1 cn2 cn3 cn4 cn5
bash tools/profile.sh p29 bs3 cc3 ci0 cn0 cn1 cn2 cn3 cn4 cn5
cp "$root"/src/co?.cu src/
bash tools/test.sh build r87 src/co?.cu
python3 -B tools/validate_batch.py r87 ./co?.so
python3 -B tools/probe_cases.py ./aw1.so ./ax2.so ./av3.so ./co?.so >verify/probe-r87.log
MODES='D J C H L X F I Z Q' ROUNDS=17 bash tools/test.sh time r87 bs3 cc3 ci0 bw2 src/co?.cu
python3 -B tools/resources.py r{22..87} partner >verify/resources.csv
bash tools/stamps.sh C co0 co1 co2 co3 co4 co5 co6
bash tools/stamps.sh D co0 co1 co2 co3 co4 co5 co6
bash tools/stamps.sh J co0 co1 co2 co3 co4 co5 co6
MODES='D J C' bash tools/test.sh pmc sharedrank bs3 cc3 ci0 bw2 src/co?.cu
cp "$root"/src/cp?.cu src/
cp "$root"/tools/live_cases.py tools/
bash tools/test.sh build r88 src/cp?.cu
python3 -B tools/validate_batch.py r88 ./cp?.so
python3 -B tools/check_align.py bs3 ci0 ck3 ck5 cp0 cp1 cp2 cp3 cp4 cp5 cp6 >verify/align-r88.jsonl
python3 -B tools/live_cases.py bs3 ci0 ck3 ck5 cp0 cp1 cp2 cp3 cp4 cp5 cp6 >verify/live-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r88 bs3 ci0 ck3 ck5 src/cp?.cu
python3 -B tools/resources.py r{22..88} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./bs3.so ./ci0.so ./ck3.so ./ck5.so ./cp?.so >verify/residual-live.jsonl
bash tools/stamps.sh C cp0 cp1 cp2 cp3 cp4 cp5 cp6
bash tools/profile.sh p30 bs3 ci0 ck3 ck5 cp0 cp1 cp2 cp3 cp4 cp5 cp6
mkdir -p livegrid/livetest
cp -r tools livegrid/
cp schedule/bench livegrid/
cp schedule/rotated/driver.sha256 livegrid/livetest/
(
cd livegrid
names=(q09 bs3 cc3 ci0 ci2 ck2 ck3 ck5 cp1 cp3 cp4 cp5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum *.so >livetest/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time livetest "${names[@]}"
)
cp -r livegrid/livetest .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./cc3.so ./ci0.so ./ck3.so ./cp1.so ./cp5.so ./ck5.so >verify/mixed-livetest.jsonl
cp "$root"/src/cq?.cu src/
bash tools/test.sh build r89 src/cq?.cu
python3 -B tools/validate_batch.py r89 ./cq?.so
python3 -B tools/check_align.py bs3 ci0 ck5 cq0 cq1 cq2 cq3 cq4 cq5 cq6 >verify/align-r89.jsonl
MODES='C H P W D J L X F I Z' ROUNDS=23 bash tools/test.sh time r89 bs3 ci0 ck5 src/cq?.cu
python3 -B tools/resources.py r{22..89} partner >verify/resources.csv
bash tools/stamps.sh C cq0 cq1 cq2 cq3 cq4 cq5 cq6
for m in P W; do bash tools/stamps.sh "$m" bs3 ci0 ck5 cq0 cq1 cq2 cq3 cq4 cq5 cq6;done
bash tools/profile.sh p31 bs3 ci0 ck5 cq0 cq1 cq2 cq3 cq4 cq5 cq6
MODES='P W' bash tools/test.sh pmc headers bs3 ci0 ck5 cq0 cq1 cq2 cq3 cq4 cq5 cq6
cp "$root"/src/cr?.cu src/
cp "$root"/tools/scorefloor.sh tools/
bash tools/test.sh build r90 src/cr?.cu
python3 -B tools/validate_batch.py r90 ./cr?.so
python3 -B tools/check_align.py ci0 ck5 cm0 cr0 cr1 cr2 cr3 cr4 cr5 >verify/align-r90.jsonl
python3 -B tools/outside_cases.py ci0 ck5 cm0 cr0 cr1 cr2 cr3 cr4 cr5 >verify/scorefloor-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r90 ci0 ck5 cm0 src/cr?.cu
python3 -B tools/resources.py r{22..90} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ci0.so ./ck5.so ./cm0.so ./cr?.so >verify/residual-scorefloor.jsonl
bash tools/stamps.sh C cr0 cr1 cr2 cr3 cr4 cr5
bash tools/profile.sh p32 ci0 ck5 cm0 cr0 cr1 cr2 cr3 cr4 cr5
bash tools/scorefloor.sh
cp "$root"/src/cs?.cu src/
cp "$root"/tools/cachedrank.sh tools/
bash tools/test.sh build r91 src/cs?.cu
python3 -B tools/validate_batch.py r91 ./cs?.so
python3 -B tools/check_align.py ck5 cq1 cm0 cr2 cs0 cs1 cs2 cs3 cs4 cs5 >verify/align-r91.jsonl
python3 -B tools/outside_cases.py ck5 cq1 cm0 cr2 cs0 cs1 cs2 cs3 cs4 cs5 >verify/cachedrank-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r91 ck5 cq1 cm0 cr2 src/cs?.cu
python3 -B tools/resources.py r{22..91} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ck5.so ./cq1.so ./cm0.so ./cr2.so ./cs?.so >verify/residual-cachedrank.jsonl
bash tools/stamps.sh C cs0 cs1 cs2 cs3 cs4 cs5
bash tools/profile.sh p33 ck5 cq1 cm0 cr2 cs0 cs1 cs2 cs3 cs4 cs5
bash tools/cachedrank.sh
mkdir -p earlygrid/earlytest
cp -r tools earlygrid/
cp schedule/bench earlygrid/
cp schedule/rotated/driver.sha256 earlygrid/earlytest/
(
cd earlygrid
names=(q09 bs3 cc3 ci0 ck5 cq1 cn0 cn1 cn2 cn3 cn4 cn5)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum *.so >earlytest/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time earlytest "${names[@]}"
)
cp -r earlygrid/earlytest .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./ci0.so ./ck5.so ./cq1.so ./cn0.so ./cn3.so ./cn5.so ./cn1.so >verify/mixed-earlytest.jsonl
cp "$root"/src/ct?.cu src/
bash tools/test.sh build r92 src/ct?.cu
python3 -B tools/validate_batch.py r92 ./ct?.so
python3 -B tools/check_align.py ci0 ck5 cq1 cn0 cn3 ct0 ct1 ct2 ct3 ct4 ct5 >verify/align-r92.jsonl
python3 -B tools/early_cases.py ct0 ct1 ct2 ct3 ct4 ct5 >verify/once-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r92 ci0 ck5 cq1 cn0 cn3 src/ct?.cu
python3 -B tools/resources.py r{22..92} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ci0.so ./ck5.so ./cq1.so ./cn0.so ./cn3.so ./ct?.so >verify/residual-once.jsonl
bash tools/stamps.sh C ct0 ct1 ct2 ct3 ct4 ct5
bash tools/profile.sh p34 ci0 ck5 cq1 cn0 cn3 ct0 ct1 ct2 ct3 ct4 ct5
cp "$root"/tools/finish_cases.py tools/
cp "$root"/src/cu?.cu src/
bash tools/test.sh build r93 src/cu?.cu
python3 -B tools/validate_batch.py r93 ./cu?.so
python3 -B tools/check_align.py ci0 cq1 cn3 ct1 ct2 cu0 cu1 cu2 cu3 cu4 cu5 >verify/align-r93.jsonl
python3 -B tools/finish_cases.py cu0 cu1 cu2 cu3 cu4 cu5 >verify/finish-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r93 ci0 cq1 cn3 ct1 ct2 src/cu?.cu
python3 -B tools/resources.py r{22..93} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ci0.so ./cq1.so ./cn3.so ./ct1.so ./ct2.so ./cu?.so >verify/residual-finish.jsonl
bash tools/stamps.sh C cu0 cu1 cu2 cu3 cu4 cu5
bash tools/profile.sh p35 ci0 cq1 cn3 ct1 ct2 cu0 cu1 cu2 cu3 cu4 cu5
cp "$root"/tools/{lengthgrid.py,lengthgrid.sh} tools/
bash tools/lengthgrid.sh
cp "$root"/tools/{fused_cases.py,fusedrank.sh} tools/
cp "$root"/src/cv?.cu src/
bash tools/test.sh build r94 src/cv?.cu
python3 -B tools/validate_batch.py r94 ./cv?.so
python3 -B tools/check_align.py ci0 cq1 cu0 cr2 cs3 cv0 cv1 cv2 cv3 cv4 cv5 >verify/align-r94.jsonl
python3 -B tools/finish_cases.py cv0 cv1 cv2 cv3 cv4 cv5 >verify/cv-finish-cases.jsonl
python3 -B tools/fused_cases.py cq1 cu0 cr2 cs3 cv0 cv1 cv2 cv3 cv4 cv5 >verify/fusedrank-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r94 ci0 cq1 cu0 cr2 cs3 src/cv?.cu
python3 -B tools/resources.py r{22..94} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ci0.so ./cq1.so ./cu0.so ./cr2.so ./cs3.so ./cv?.so >verify/residual-fusedrank.jsonl
bash tools/stamps.sh C cv0 cv1 cv2 cv3 cv4 cv5
bash tools/profile.sh p36 ci0 cq1 cu0 cr2 cs3 cv0 cv1 cv2 cv3 cv4 cv5
bash tools/fusedrank.sh
cp "$root"/tools/{place_build.py,placement.sh,selector_elf.py} tools/
cp "$root"/tools/relocations.py tools/
python3 -B tools/selector_elf.py ci0 ck3 ck5 cp1 cp5 >verify/selector-live.txt
python3 -B tools/relocations.py verify/selector-live.txt >verify/relocation-live.txt
bash tools/placement.sh
(cd placement && python3 -B ../tools/relocations.py results/elf.txt >results/relocations.txt)
cp "$root"/tools/wide_cases.py tools/
cp "$root"/src/cw?.cu src/
bash tools/test.sh build r95 src/cw?.cu
python3 -B tools/validate_batch.py r95 ./cw?.so
python3 -B tools/check_align.py ci0 cq1 cu0 cv1 cv4 cw0 cw1 cw2 cw3 cw4 cw5 >verify/align-r95.jsonl
python3 -B tools/finish_cases.py cw0 cw1 cw2 cw3 cw4 cw5 >verify/cw-finish-cases.jsonl
python3 -B tools/wide_cases.py cq1 cu0 cv4 cw0 cw1 cw2 cw3 cw4 cw5 >verify/wide-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r95 ci0 cq1 cu0 cv1 cv4 src/cw?.cu
python3 -B tools/resources.py r{22..95} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./ci0.so ./cq1.so ./cu0.so ./cv1.so ./cv4.so ./cw?.so >verify/residual-earlywide.jsonl
bash tools/stamps.sh C cw0 cw1 cw2 cw3 cw4 cw5
bash tools/profile.sh p37 ci0 cq1 cu0 cv1 cv4 cw0 cw1 cw2 cw3 cw4 cw5
cp "$root"/tools/slide_cases.py tools/
cp "$root"/src/cx?.cu src/
bash tools/test.sh build r96 src/cx?.cu
python3 -B tools/validate_batch.py r96 ./cx?.so
python3 -B tools/check_align.py cq1 cu0 cv4 cw4 cw5 cx0 cx1 cx2 cx3 cx4 cx5 >verify/align-r96.jsonl
python3 -B tools/finish_cases.py cx0 cx1 cx2 cx3 cx4 cx5 >verify/cx-finish-cases.jsonl
python3 -B tools/slide_cases.py cq1 cw4 cw5 cx0 cx1 cx2 cx3 cx4 cx5 >verify/slide-cases.jsonl
MODES='C H L D J X F I Z' ROUNDS=17 bash tools/test.sh time r96 cq1 cu0 cv4 cw4 cw5 src/cx?.cu
python3 -B tools/resources.py r{22..96} partner >verify/resources.csv
python3 -B tools/residual.py ./aw1.so ./cq1.so ./cu0.so ./cv4.so ./cw4.so ./cw5.so ./cx?.so >verify/residual-slide.jsonl
bash tools/stamps.sh C cx0 cx1 cx2 cx3 cx4 cx5
bash tools/profile.sh p38 cq1 cu0 cv4 cw4 cw5 cx0 cx1 cx2 cx3 cx4 cx5
mkdir -p choicegrid/choice
cp -r tools choicegrid/
cp schedule/bench choicegrid/
cp schedule/rotated/driver.sha256 choicegrid/choice/
(
cd choicegrid
names=(q09 bs3 ci0 ck5 cq1 cq4 cu0 cv4 cw4 cw5 cx3 cx4)
for n in "${names[@]}";do ln -s "../$n.so" "$n.so";done
sha256sum *.so >choice/libs.sha256
MODES='C H A L D J F M S Q O R T P W U N K V Y X I Z' ROUNDS=24 bash tools/test.sh time choice "${names[@]}"
)
cp -r choicegrid/choice .
MIXED_ROUNDS=31 python3 -B tools/mixed.py ./q09.so ./aw1.so ./bs3.so ./ci0.so ./ck5.so ./cq1.so ./cq4.so ./cu0.so ./cv4.so ./cw4.so ./cw5.so ./cx3.so ./cx4.so >verify/mixed-choice.jsonl
cp "$root"/tools/progression_cases.py tools/
cp "$root"/src/cy?.cu src/
bash tools/test.sh build r97 src/cy?.cu
python3 -B tools/validate_batch.py r97 ./cy?.so
python3 -B tools/check_align.py cq1 cu0 cv4 cw4 cx3 cy0 cy1 cy2 cy3 cy4 cy5 >verify/align-r97.jsonl
python3 -B tools/progression_cases.py cq1 cu0 cv4 cw4 cx3 cy0 cy1 cy2 cy3 cy4 cy5 >verify/progression-cases.jsonl
MODES='I C H X Z L D J F' ROUNDS=23 bash tools/test.sh time r97 cq1 cu0 cv4 cw4 cx3 src/cy?.cu
python3 -B tools/resources.py r{22..97} partner >verify/resources.csv
bash tools/stamps.sh C cy0 cy1 cy2 cy3 cy4 cy5
bash tools/stamps.sh I cq1 cu0 cv4 cw4 cx3 cy0 cy1 cy2 cy3 cy4 cy5
bash tools/profile.sh p39 cq1 cu0 cv4 cw4 cx3 cy0 cy1 cy2 cy3 cy4 cy5
MODES='I' bash tools/test.sh pmc progression cq1 cu0 cv4 cw4 cx3 src/cy?.cu
(
cd cachedrank
sha256sum --quiet -c results/manifest
sha256sum --quiet -c ../hot/compare.sha
for m in a b; do bash tools/stamps.sh "$m" cq1 cr2 cs0 cs1 cs3 cs4;done
MODES='a b' bash tools/test.sh pmc metrics-mixedrank cq1 cr2 cs0 cs1 cs3 cs4
)
bash tools/verify.sh
