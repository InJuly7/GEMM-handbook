#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"/..
sha256sum -c evidence/pins.sha >evidence/pins.log
python3 -B tools/summarize.py >evidence/timing.csv
python3 -B tools/counters.py >evidence/counters.csv
python3 -B tools/critical.py >evidence/critical.csv
for file in evidence/steps/*.json; do
    IFS=- read -r batch mode parent child <<<"$(basename "$file" .json)"
    echo "$batch $mode $parent -> $child"
    if ! result=$(python3 -B ../../.agents/skills/kernel-decompose/scripts/check_step.py "$file" --case "$mode" --target-case "$mode" --catalog ../../third-party/kernel-opt-handbook/curriculum.json 2>&1); then
        if [[ $result != *"至少一轮未超过噪声"* ]];then
            echo "$result" >&2
            exit 1
        fi
        echo "保留实测，不计为稳定收益。"
    fi
    echo "$result"
done >evidence/checks.log
python3 -B tools/comparison.py > comparison.md
python3 -B tools/audit.py > evidence/verify/audit.txt
python3 -B tools/regression.py r19 RTAOCFSMUQD l2 q09 s34 f2 > round19.md
python3 -B tools/regression.py extended CAORTFSMPUNIDJHZLXYKQVW l2 r22 q09 s40 f2 > extended.md
python3 -B tools/mixed_report.py >mixed.md
python3 -B tools/patches.py
python3 -B tools/regression.py confirm CAORTFSMPUNIDJHZLXYKQVW i2 r22 q09 s40 l2 >confirm.md
python3 -B tools/regression.py repeat CO i2 r22 q09 s40 l2 >repeat.md
python3 -B tools/regression.py redo A i2 r22 q09 s40 l2 >redo.md
python3 -B tools/mixed_report.py final >mixed-final.md
python3 -B tools/chart.py >evidence/critical.svg
python3 -B tools/mixed_report.py repeat >mixed-repeat.md
python3 -B tools/regression.py r22 AORTC u3 q09 i2 u0 u1 u2 u5 >round22.md
python3 -B tools/regression.py r23 AORTCF u3 q09 i2 ab0 ab1 ab2 >round23.md
python3 -B tools/regression.py sweep CAORTFSMPUNIDJHZLXYKQVW u3 q09 s40 i2 >sweep.md
python3 -B tools/regression.py r27 AORTCF af2 u3 s66 af0 af1 >round27.md
python3 -B tools/regression.py r28 ICFHXDJL ag1 q09 u3 s66 ag0 ag2 >round28.md
python3 -B tools/critical.py all >evidence/paths.csv
python3 -B tools/sensitivity.py >evidence/sensitivity.csv
python3 -B tools/regression.py r30 CIXDJHLF aj2 u3 ag1 aj0 aj1 aj3 >round30.md
python3 -B tools/path_table.py
python3 -B tools/regression.py r31 IXCHFDJZL ak2 u3 aj2 ak0 ak1 >round31.md
python3 -B tools/regression.py r32 CDJIXZLH al0 u3 ak2 al1 al2 al3 >round32.md
python3 -B tools/regression.py r33 DJCIXHZL am0 u3 ak2 am1 am2 am3 >round33.md
python3 -B tools/distribution_report.py >distribution.md
python3 -B tools/regression.py r34 DJCHXIZL an2 u3 ak2 am0 an0 an1 an3 >round34.md
python3 -B tools/regression.py r35 DJCHXIZLF ao0 u3 ak2 an2 ao1 ao2 >round35.md
python3 -B tools/regression.py r36 DJCHXIZLF ap1 u3 ak2 an2 ao1 ap0 ap2 ap3 >round36.md
python3 -B tools/resource_report.py >resources.md
python3 -B tools/regression.py r38 CDJIXF ar1 ak2 an2 aq1 >round38.md
python3 -B tools/regression.py r39 CDJIXHFL as4 u3 ak2 ar3 as1 as3 as5 >round39.md
python3 -B tools/regression.py pressure CDJ ar1 u3 an2 aq1 >pressure.md
python3 -B tools/pressure_report.py >pressure-stage.md
python3 -B tools/regression.py r40 CDJIXHLF at4 u3 ak2 aq1 at1 at2 at3 >round40.md
python3 -B tools/sweep_report.py gridscan --export >gridscan.md
python3 -B tools/dashboard.py >dashboard.html
python3 -B tools/distribution_report.py guarded >guarded.md
python3 -B tools/regression.py r41 CHDJIXZLF au4 u3 ak2 as4 at3 au2 au3 au5 >round41.md
python3 -B tools/distribution_report.py prefix >prefix.md
python3 -B tools/distribution_report.py granularity >granularity.md
python3 -B tools/regression.py r42 CHDJIXZLF av3 u3 at4 as4 au4 au5 av1 av4 av5 >round42.md
python3 -B tools/regression.py r43 CJDFIXHL aw1 ak2 b32 au4 av1 av3 aw0 aw2 aw3 >round43.md
python3 -B tools/regression.py r44 CDJIXFHL ax2 u3 b32 av1 av3 aw1 aw3 ax0 ax1 ax3 >round44.md
python3 -B tools/regression.py finalist CAORTFSMPUNIDJHZLXYKQVW aw1 r22 q09 s66 u3 b32 av3 ax2 >finalist.md
python3 -B tools/regression.py finalist CAORTFSMPUNIDJHZLXYKQVW ax2 q09 u3 b32 av3 aw1 >fused.md
python3 -B tools/mixed_report.py winners >mixed-winners.md
python3 -B tools/distribution_report.py edge-final >edge-final.md
python3 -B tools/final_paths.py >final-paths.md
python3 -B tools/routes.py >routes.md
python3 -B tools/regression.py r45 CHDJIXFLZ ay3 u3 aw1 av3 ay0 ay1 ay2 ay4 >round45.md
python3 -B tools/distribution_report.py edge-probe >edge-probe.md
python3 -B tools/regression.py r46 DJCFIXHM az3 aw1 av3 ax2 az0 az1 az2 az4 >round46.md
python3 -B tools/regression.py recheck AOCFJ aw1 s66 u3 b32 av3 >recheck.md
python3 -B tools/regression.py compact CAORTFSMPUNIDJHZLXYKQVW ay3 q09 u3 b32 aw1 ay1 ay4 >compact.md
python3 -B tools/mixed_report.py compact >mixed-compact.md
python3 -B tools/residual_report.py >residual.md
python3 -B tools/regression.py r47 CHLDJFIXZ ba2 aw1 ay2 ay3 ay4 ba0 ba1 ba3 ba4 >round47.md
python3 -B tools/cache_report.py >cache.md
python3 -B tools/regression.py r48 CHLDJFIXZ bb2 aw1 ay2 ay3 bb0 bb1 bb3 >round48.md
python3 -B tools/residual_report.py residual-sample >residual-sample.md
python3 -B tools/shared_probe.py >shared-probe.md
python3 -B tools/regression.py r49 CHLDJFIXZ bc4 aw1 ay3 bb2 bb3 bc0 bc1 bc2 bc3 >round49.md
python3 -B tools/residual_report.py residual-guard >residual-guard.md
python3 -B tools/mixed_report.py guard >mixed-guard.md
python3 -B tools/regression.py tilerepeat CHLDJ ba3 aw1 ay2 ay3 ba2 bb1 bb2 bc2 bc4 >tile-repeat.md
python3 -B tools/regression.py r50 CHFLDJXIZPQW bd2 u3 aw1 ay3 bd0 bd1 bd3 >round50.md
python3 -B tools/regression.py guardrepeat CHLDJFIXZ bc2 aw1 ay3 bb2 bb3 bc0 bc1 bc3 bc4 >guard-repeat.md
python3 -B tools/rotation_report.py >rotation.md
python3 -B tools/paired_report.py >paired.md
python3 -B tools/regression.py r51 LJCHXIFDZP be0 ay3 bd2 be1 be2 be3 >round51.md
python3 -B tools/sweep_report.py >wide.md
python3 -B tools/regression.py r52 LCHJDXFIZ bf2 ay3 bd2 be0 bf0 bf1 bf3 >round52.md
python3 -B tools/groups_report.py >groups.md
python3 -B tools/regression.py r53 CHLJXFDIZPQW bg2 ay3 bd2 be0 bf1 bf2 bg0 bg1 bg3 bg4 >round53.md
python3 -B tools/regression.py r53 CHLJXFDIZPQW bg1 ay3 bd2 be0 bf1 bf2 bg0 bg2 bg3 bg4 >by-length.md
python3 -B tools/regression.py r54 CHLJXDFPIZQW bh0 ay3 bf2 bg0 bg1 bg2 bh1 bh2 bh3 bh4 >round54.md
python3 -B tools/regression.py grouped CAORTFSMPUNIDJHZLXYKQVW bg1 q09 u3 b32 aw1 ay3 ay4 bf2 bg0 >grouped.md
python3 -B tools/mixed_report.py grouped >mixed-grouped.md
python3 -B tools/regression.py prefetch CAORTFSMPUNIDJHZLXYKQVW bh0 q09 u3 b32 aw1 ay3 ay4 bg1 >prefetch.md
python3 -B tools/mixed_report.py prefetch >mixed-prefetch.md
python3 -B tools/prefetch_report.py >prefetch-paths.md
python3 -B tools/regression.py r55 CHLJXDFZPI bi2 ay3 bg1 bh0 bi0 bi1 bi3 >round55.md
python3 -B tools/extra_checks.py anchor >evidence/verify/anchor-audit.txt
python3 -B tools/sweep_report.py anchorwide >anchorwide.md
python3 -B tools/extra_checks.py ranks >evidence/verify/rank-audit.txt
python3 -B tools/regression.py r56 CHLDJFXIZ bj2 ay3 bg1 bh0 bj0 bj1 bj3 bj4 >round56.md
python3 -B tools/rank_report.py >rank.md
python3 -B tools/regression.py r57 AORTCHLJXFDZ bk1 b32 ay3 bg1 bh0 bk0 bk2 bk3 bk4 bk5 >round57.md
python3 -B tools/check_smoke.py >evidence/verify/quick-audit.txt
python3 -B tools/regression.py r58 DJCHLIXFZAO bl0 ay3 ay4 az3 bg1 bh0 bl1 bl2 bl3 >round58.md
python3 -B tools/sparse_report.py >sparse.md
python3 -B tools/extra_checks.py tail >evidence/verify/tail-audit.txt
python3 -B tools/extra_checks.py list >evidence/verify/list-audit.txt
python3 -B tools/regression.py r59 CHLJXDFI bm1 bh0 bi2 bm0 bm2 >round59.md
python3 -B tools/sweep_report.py listwide >listwide.md
python3 -B tools/regression.py r60 AORTCHLJXDFIPZ bn4 ay3 bh0 bj2 bk1 bn0 bn1 bn2 bn3 >round60.md
python3 -B tools/regression.py r60 AORTCHLJXDFIPZ bn1 ay3 bh0 bj2 bk1 bn0 bn2 bn3 bn4 >combined.md
python3 -B tools/short_report.py >short.md
python3 -B tools/regression.py r61 DJCHLIXFZAO bo2 ay4 az3 bh0 bl0 bn1 bo0 bo1 bo3 bo4 >round61.md
python3 -B tools/regression.py r62 FCJDHLXIZAO bp3 bh0 bl0 bn1 bo0 bp0 bp1 bp2 bp4 bp5 >round62.md
python3 -B tools/extra_checks.py list tail r63 >evidence/verify/gated-audit.txt
python3 -B tools/regression.py r63 JDCHLXFIAO bq4 bh0 bi2 bm1 bq0 bq1 bq2 bq3 bq5 >round63.md
python3 -B tools/sweep_report.py gatedwide >gatedwide.md
python3 -B tools/route_report.py >routes.md
python3 -B tools/rotation_report.py assembly >assembly-rotation.md
python3 -B tools/regression.py assembly CAORTFSMPUNIDJHZLXYKQVW bn1 q09 u3 b32 aw1 ay3 ay4 bh0 bn4 bl0 >assembly.md
python3 -B tools/regression.py assembly CAORTFSMPUNIDJHZLXYKQVW bn4 q09 u3 b32 aw1 ay3 ay4 bh0 bn1 bl0 >assembly-bn4.md
python3 -B tools/regression.py assembly CAORTFSMPUNIDJHZLXYKQVW bl0 q09 u3 b32 aw1 ay3 ay4 bh0 bn1 bn4 >assembly-bl0.md
python3 -B tools/mixed_report.py assembly >mixed-assembly.md
python3 -B tools/combined_paths.py >combined-paths.md
python3 -B tools/regression.py r64 CHLDJFXIZ br2 bh0 bn1 bn4 br0 br1 br3 br4 br5 >round64.md
python3 -B tools/select_check.py >evidence/verify/selector.txt
python3 -B tools/sgpr_report.py >sgpr.md
python3 -B tools/regression.py r65 CHLXIFDJZ bs3 bn1 bn4 br0 bs0 bs1 bs2 bs4 >round65.md
python3 -B tools/emit_report.py >emit.md
python3 -B tools/extra_checks.py list tail r66 >evidence/verify/pair-audit.txt
python3 -B tools/route_report.py r66 >routes-pair.md
python3 -B tools/regression.py r66 JDCHLXFIAO bt2 bn1 bq1 bq4 bt0 bt1 bt3 bt4 bt5 >round66.md
python3 -B tools/sweep_report.py pairwide >pairwide.md
python3 -B tools/check_smoke.py bn4 >evidence/verify/quick-bn4-audit.txt
python3 -B tools/rotation_report.py twins >twins-rotation.md
python3 -B tools/twin_report.py >twins.md
python3 -B tools/regression.py r67 CHLDJXFIZ bu2 bn4 br1 br2 bu0 bu1 bu3 bu4 bu5 >round67.md
python3 -B tools/residual_report.py residual-window bn4 bu2 >residual-window.md
python3 -B tools/residual_report.py residual-window bn4 bu1 >residual-full.md
python3 -B tools/verify_align.py r68 >evidence/verify/align-r68.txt
python3 -B tools/window_report.py >window-paths.md
python3 -B tools/regression.py r68 CHLDJXFIZQM bv2 bn4 br2 bs3 bv0 bv1 bv3 bv4 bv5 bv6 >round68.md
python3 -B tools/regression.py r68 CHLDJXFIZQM bs3 bn4 br2 bv0 bv1 bv2 bv3 bv4 bv5 bv6 >repeat-bs3.md
python3 -B tools/align_report.py >aligned.md
python3 -B tools/phase_report.py >phase.md
python3 -B tools/rotation_report.py scatter >scatter-rotation.md
python3 -B tools/regression.py scatter CAORTFSMPUNIDJHZLXYKQVW bs3 q09 ay3 bh0 bn4 br2 bs1 bv0 bv1 bv2 bv3 bv4 >scatter.md
python3 -B tools/regression.py scatter CAORTFSMPUNIDJHZLXYKQVW bv0 q09 ay3 bh0 bn4 br2 bs1 bs3 bv1 bv2 bv3 bv4 >scatter-bv0.md
python3 -B tools/regression.py scatter CAORTFSMPUNIDJHZLXYKQVW bv2 q09 ay3 bh0 bn4 br2 bs1 bs3 bv0 bv1 bv3 bv4 >scatter-bv2.md
python3 -B tools/regression.py scatter CAORTFSMPUNIDJHZLXYKQVW bv4 q09 ay3 bh0 bn4 br2 bs1 bs3 bv0 bv1 bv2 bv3 >scatter-bv4.md
python3 -B tools/mixed_report.py scatter >mixed-scatter.md
python3 -B tools/regression.py r69 DJCHLXFIZQ bw2 bn4 bo2 bs3 bw0 bw1 bw3 bw4 bw5 >round69.md
python3 -B tools/regression.py r69 DJCHLXFIZQ bw3 bn4 bo2 bs3 bw0 bw1 bw2 bw4 bw5 >long-general.md
python3 -B tools/longout.py longout >longout.md
python3 -B tools/extra_checks.py list tail r70 >evidence/verify/bx-audit.txt
python3 -B tools/regression.py r70 JDCHLXFIAO bx1 bn4 bt0 bt2 bx0 bx2 bx3 >round70.md
python3 -B tools/sweep_report.py frequencywide >frequencywide.md
python3 -B tools/frequency_report.py >frequency.md
python3 -B tools/regression.py r71 CHLDJXFIZ by5 bn4 bs3 by0 by1 by2 by3 by4 by6 >round71.md
python3 -B tools/edge_review.py >edge4.md
python3 -B tools/residual_report.py residual-spread bs3 by5 >residual-spread.md
python3 -B tools/spread_report.py >spread.md
python3 -B tools/verify_align.py r72 >evidence/verify/align-r72.txt
python3 -B tools/regression.py r72 CHLDJXFIZ bz1 bn4 bs3 bu1 bz0 bz2 bz3 bz4 bz5 bz6 >round72.md
python3 -B tools/regression.py r72 CHLDJXFIZ bz4 bn4 bs3 bu1 bz0 bz1 bz2 bz3 bz5 bz6 >packed-repeat.md
python3 -B tools/residual_report.py residual-both bs3 bz1 >residual-both.md
python3 -B tools/residual_report.py residual-both bs3 bz4 >residual-packed.md
python3 -B tools/store_report.py r72 >packed-stores.md
python3 -B tools/verify_align.py r73 >evidence/verify/align-r73.txt
python3 -B tools/regression.py r73 CHLDJXFIZ ca5 bn4 bs3 bv0 bv1 ca0 ca1 ca2 ca3 ca4 >round73.md
python3 -B tools/store_report.py r73 >vector-stores.md
python3 -B tools/check_smoke.py bs3 >evidence/verify/quick-bs3-audit.txt
python3 -B tools/across.py >across.md
python3 -B tools/regression.py r74 DJCHLXFIZQ cb1 bs3 bo2 bw1 bw2 cb0 cb2 cb3 cb4 cb5 cb6 >round74.md
python3 -B tools/regression.py r74 DJCHLXFIZQ bw2 bs3 bo2 bw1 cb0 cb1 cb2 cb3 cb4 cb5 cb6 >long-repeat.md
python3 -B tools/longout.py ldsout >ldsout.md
python3 -B tools/regression.py r75 DJCHLXFIZQ cc3 bs3 bw3 bw2 cc0 cc1 cc2 cc4 cc5 cc6 >round75.md
python3 -B tools/regression.py r75 DJCHLXFIZQ cc1 bs3 bw3 bw2 cc0 cc2 cc3 cc4 cc5 cc6 >emit-scan.md
python3 -B tools/longout.py dppout >dppout.md
python3 -B tools/extra_checks.py list tail r76 >evidence/verify/cd-audit.txt
python3 -B tools/regression.py r76 JDCHLXFIAO cd0 bn4 bt2 bx1 cd1 cd2 cd3 >round76.md
python3 -B tools/frequency_report.py conditional cd0 >conditional.md
python3 -B tools/sweep_report.py condwide >condwide.md
python3 -B tools/slot_report.py >slots.md
python3 -B tools/verify_align.py r77 >evidence/verify/align-r77.txt
python3 -B tools/regression.py r77 CHLDJXFIZ ce2 bn4 bs3 bv0 bv4 ce0 ce1 ce3 ce4 ce5 >round77.md
python3 -B tools/stage_report.py 77 >banks.md
python3 -B tools/rotation_report.py packing >packing-rotation.md
python3 -B tools/regression.py packing CAORTFSMPUNIDJHZLXYKQVW bz4 q09 bn4 bs3 bv0 bv2 by5 bu1 bz1 bz2 ce0 ce4 >packing.md
python3 -B tools/regression.py packing CAORTFSMPUNIDJHZLXYKQVW bz2 q09 bn4 bs3 bv0 bv2 by5 bu1 bz1 bz4 ce0 ce4 >packing-bz2.md
python3 -B tools/mixed_report.py packing >mixed-packing.md
python3 -B tools/verify_align.py r78 >evidence/verify/align-r78.txt
python3 -B tools/regression.py r78 CHLDJXFIZ cf0 bn4 bs3 bz2 cf1 cf2 cf3 cf4 cf5 cf6 >round78.md
python3 -B tools/residual_report.py residual-bands bz2 cf0 >residual-bands.md
python3 -B tools/stage_report.py 78 >bands.md
python3 -B tools/verify_align.py r79 >evidence/verify/align-r79.txt
python3 -B tools/regression.py r79 CHLDJXFIZ cg4 bs3 ca5 bz2 bz4 cf0 cg0 cg1 cg2 cg3 cg5 cg6 >round79.md
python3 -B tools/residual_report.py residual-vector ca5 cg4 >residual-vector.md
python3 -B tools/stage_report.py 79 >vector-bands.md
python3 -B tools/verify_align.py r80 >evidence/verify/align-r80.txt
python3 -B tools/regression.py r80 CHLDJXFIZ ch1 bn4 bs3 bz2 ch0 ch2 ch3 ch4 ch5 ch6 >round80.md
python3 -B tools/stage_report.py 80 >popular.md
python3 -B tools/residual_report.py residual-popular bs3 ch1 >residual-popular.md
python3 -B tools/hot_report.py >hot.md
python3 -B tools/verify_align.py r81 >evidence/verify/align-r81.txt
python3 -B tools/regression.py r81 DJCHLXFIZQ ci0 bs3 bv0 ca5 cc1 cc3 ci1 ci2 ci3 ci4 ci5 >round81.md
python3 -B tools/stage_report.py 81 >ci-paths.md
python3 -B tools/rotation_report.py general >general-rotation.md
python3 -B tools/regression.py general CAORTFSMPUNIDJHZLXYKQVW cc3 q09 bn4 bs3 bw3 cc1 cc5 bv0 ca5 ci0 ci2 ci5 >general.md
python3 -B tools/regression.py general CAORTFSMPUNIDJHZLXYKQVW ci0 q09 bn4 bs3 bw3 cc1 cc3 cc5 bv0 ca5 ci2 ci5 >general-ci0.md
python3 -B tools/regression.py general CAORTFSMPUNIDJHZLXYKQVW ci2 q09 bn4 bs3 bw3 cc1 cc3 cc5 bv0 ca5 ci0 ci5 >general-ci2.md
python3 -B tools/mixed_report.py general >mixed-general.md
python3 -B tools/issue_check.py >evidence/verify/issue-select.txt
python3 -B tools/regression.py r82 DJCHLXFIZQ cj1 bs3 cc3 bw2 cj0 cj2 cj3 >round82.md
python3 -B tools/speculate_report.py >speculate.md
python3 -B tools/check_smoke.py cc3 >evidence/verify/quick-cc3-audit.txt
python3 -B tools/cross_issue.py >cross-issue.md
python3 -B tools/verify_align.py r83 >evidence/verify/align-r83.txt
python3 -B tools/regression.py r83 CHLDJXFIZ ck5 bs3 cc3 ci0 ck0 ck1 ck2 ck3 ck4 >round83.md
python3 -B tools/residual_report.py residual-partial ci0 ck5 >residual-partial.md
python3 -B tools/stage_report.py 83 >partial.md
python3 -B tools/verify_align.py r84 >evidence/verify/align-r84.txt
python3 -B tools/verify_outside.py outside >evidence/verify/outside-cases.txt
python3 -B tools/regression.py r84 CHLDJXFIZ cl2 bs3 cc3 ci0 cl0 cl1 cl3 cl4 cl5 >round84.md
python3 -B tools/residual_report.py residual-outside ci0 cl2 >residual-outside.md
python3 -B tools/stage_report.py 84 >outside-paths.md
python3 -B tools/cross_tail.py >cross-tail.md
python3 -B tools/hot_report.py outside >outside.md
python3 -B tools/verify_align.py r85 >evidence/verify/align-r85.txt
python3 -B tools/verify_outside.py direct >evidence/verify/direct-cases.txt
python3 -B tools/regression.py r85 CHLDJXFIZ cm0 bs3 cc3 ci0 cm1 cm2 cm3 cm4 cm5 >round85.md
python3 -B tools/residual_report.py residual-direct ci0 cm0 >residual-direct.md
python3 -B tools/stage_report.py 85 >direct-paths.md
python3 -B tools/proposal.py >proposal.md
python3 -B tools/hot_report.py direct >direct.md
python3 -B tools/mixed_report.py issue >mixed-issue.md
python3 -B tools/rotation_report.py mirrors >mirrors-rotation.md
python3 -B tools/mirror_report.py >mirrors.md
python3 -B tools/bottleneck.py >bottleneck.md
python3 -B tools/verify_align.py r86 >evidence/verify/align-r86.txt
python3 -B tools/regression.py r86 CHLDJXFIZ cn3 bs3 cc3 ci0 cn0 cn1 cn2 cn4 cn5 >round86.md
python3 -B tools/regression.py r86 CHLDJXFIZ cn1 bs3 cc3 ci0 cn0 cn2 cn3 cn4 cn5 >early-cn1.md
python3 -B tools/early_report.py >early.md
python3 -B tools/residual_report.py residual-early ci0 cn3 >residual-early.md
python3 -B tools/check_smoke.py ci0 >evidence/verify/quick-ci0-audit.txt
python3 -B tools/cross_early.py >cross-early.md
python3 -B tools/regression.py r87 DJCHLXFIZQ co0 bs3 cc3 ci0 bw2 co1 co2 co3 co4 co5 co6 >round87.md
python3 -B tools/regression.py r87 DJCHLXFIZQ co3 bs3 cc3 ci0 bw2 co0 co1 co2 co4 co5 co6 >shared-co3.md
python3 -B tools/speculate_report.py sharedrank >sharedrank.md
python3 -B tools/verify_align.py r88 >evidence/verify/align-r88.txt
python3 -B tools/verify_live.py >evidence/verify/live-cases.txt
python3 -B tools/regression.py r88 CHLDJXFIZ cp1 bs3 ci0 ck3 ck5 cp0 cp2 cp3 cp4 cp5 cp6 >round88.md
python3 -B tools/stage_report.py 88 >live-paths.md
python3 -B tools/residual_report.py residual-live ck5 cp1 >residual-live.md
python3 -B tools/rotation_report.py livetest >live-rotation.md
python3 -B tools/mixed_report.py livetest >mixed-livetest.md
python3 -B tools/issue_check.py live >evidence/verify/live-select.txt
python3 -B tools/regression.py livetest CAORTFSMPUNIDJHZLXYKQVW ck5 q09 bs3 cc3 ci0 ci2 ck2 ck3 cp1 cp3 cp4 cp5 >live.md
python3 -B tools/regression.py livetest CAORTFSMPUNIDJHZLXYKQVW cp5 q09 bs3 cc3 ci0 ci2 ck2 ck3 ck5 cp1 cp3 cp4 >live-cp5.md
python3 -B tools/place_code.py >place-code.md
python3 -B tools/verify_align.py r89 >evidence/verify/align-r89.txt
python3 -B tools/regression.py r89 CHPWDJLXFIZ cq1 bs3 ci0 ck5 cq0 cq2 cq3 cq4 cq5 cq6 >round89.md
python3 -B tools/regression.py r89 CHPWDJLXFIZ cq4 bs3 ci0 ck5 cq0 cq1 cq2 cq3 cq5 cq6 >headers-cq4.md
python3 -B tools/header_report.py >headers.md
python3 -B tools/probe_bounds.py >evidence/verify/probe-bounds.txt
python3 -B tools/verify_align.py r90 >evidence/verify/align-r90.txt
python3 -B tools/verify_outside.py scorefloor >evidence/verify/scorefloor-cases.txt
python3 -B tools/stage_report.py 90 >floor-paths.md
python3 -B tools/regression.py r90 CHLDJXFIZ cr2 ci0 ck5 cm0 cr0 cr1 cr3 cr4 cr5 >round90.md
python3 -B tools/residual_report.py residual-scorefloor ck5 cr2 >residual-scorefloor.md
python3 -B tools/hot_report.py scorefloor >scorefloor.md
python3 -B tools/verify_align.py r91 >evidence/verify/align-r91.txt
python3 -B tools/verify_outside.py cachedrank >evidence/verify/cachedrank-cases.txt
python3 -B tools/stage_report.py 91 >cached-paths.md
python3 -B tools/regression.py r91 CHLDJXFIZ cs1 ck5 cq1 cm0 cr2 cs0 cs2 cs3 cs4 cs5 >round91.md
python3 -B tools/residual_report.py residual-cachedrank cq1 cs1 >residual-cachedrank.md
python3 -B tools/hot_report.py cachedrank >cachedrank.md
