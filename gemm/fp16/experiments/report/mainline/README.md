# FP16 主线实验记录

**历史口径** 前 25 行为改写前的筛选, Humming 源码和报告链接指向[独立 CUDA 版](../standalone/README.md). 旧版代码与报告完整保存在该说明的 before 目录.

[阅读路线](../../../mainline/report/README.md) / [实验索引](../../README.md) / [独立复测](validation.md) / [新输入配对摘要](fresh.tsv)

本表前 25 行保留初筛基线, 原始直接基线来自源码头. 现行路线另见[分步实测](../steps/README.md). 两者不同时, 记录内保留两组配对. 历史 G 与新输入 G 各自使用同批日志, 不跨批求平均.

| 逐版记录 | 采集 ID | 原始直接基线 | 保留基线 | 历史批次 | 历史 G | 复测 G | 去向 |
|---|---|---|---|---|---:|---:|---|
| [thread_tile_4x8](thread_tile_4x8.md) | p00_thread4 | - | - | cleanL | - | - | 起点 |
| [thread_tile_8x8](thread_tile_8x8.md) | p01_thread8 | p00_thread4 | p00_thread4 | cleanL | +4.81198% | +4.82574% | 保留 |
| [stage_a](stage_a.md) | p02_stage_a | p01_thread8 | p01_thread8 | cleanL | +59.87783% | +59.85099% | 保留 |
| [stage_b](stage_b.md) | p03_stage_b | p02_stage_a | p02_stage_a | cleanL | +8.89216% | +8.94259% | 保留 |
| [vector_a](vector_a.md) | p04_vector_a | p03_stage_b | p03_stage_b | cleanL | +6.37538% | +6.38832% | 保留 |
| [vector_b](vector_b.md) | p05_vector_b | p04_vector_a | p04_vector_a | cleanL | +5.50267% | +5.52664% | 保留 |
| [mma](mma.md) | p06_mma | p05_vector_b | p05_vector_b | cleanL | +54.45526% | +54.82809% | 保留 |
| [ldmatrix_a](ldmatrix_a.md) | p07_ld_a | p06_mma | p06_mma | cleanL | +6.15089% | +6.12416% | 保留 |
| [pad_b](pad_b.md) | p08_pad_b | p07_ld_a | p07_ld_a | cleanL | +18.93877% | +19.03998% | 保留 |
| [10_ld_b](10_ld_b.md) | p09_ld_b | p08_pad_b | p08_pad_b | cleanL | -4.66279% | -4.87442% | 归档, 历史未过线 |
| [11_xor_a](11_xor_a.md) | p10_xor_a | p09_ld_b | p08_pad_b | cleanL | -1.80793% | -2.01327% | 归档, 历史未过线 |
| [12_async_b](12_async_b.md) | p11_async_b | p10_xor_a | p08_pad_b | cleanL | +1.02609% | +0.90692% | 归档, 复测未过线 |
| [dual_async](dual_async.md) | p12_async_a | p11_async_b | p08_pad_b | cleanL | +7.21476% | +7.10412% | 保留 |
| [14_slots](14_slots.md) | p13_slots | p12_async_a | p12_async_a | finalL | -3.13571% | -3.23824% | 归档, 历史未过线 |
| [15_pingpong](15_pingpong.md) | p14_pingpong | p13_slots | p12_async_a | finalL | -2.69258% | -2.68578% | 归档, 历史未过线 |
| [next_a](next_a.md) | p15_next_a | p14_pingpong | p12_async_a | finalL | +5.29115% | +5.28996% | 保留 |
| [mma_prepacked](mma_prepacked.md) | m00_base | - | - | humming | - | - | 归档, 历史批首, [失败配对](../mainline/mma_prepacked.md) |
| [18_flat_b](18_flat_b.md) | m01_flat | m00_base | m00_base | humming | +0.84882% | +0.72788% | 归档, 预排分支 |
| [19_three_stages](19_three_stages.md) | m02_ring | m01_flat | m00_base | humming | +0.81772% | +0.72753% | 归档, 预排分支 |
| [consumer_unroll](consumer_unroll.md) | m03_unroll | m02_ring | m00_base | humming | +2.54745% | +2.46143% | 归档, 预排分支 |
| [21_persistent](21_persistent.md) | m04_persistent | m03_unroll | m03_unroll | humming | -0.43927% | -0.34208% | 归档, 预排分支 |
| [22_cta_64x256](22_cta_64x256.md) | m05_cta | m04_persistent | m03_unroll | humming | -3.03895% | -2.69086% | 归档, 预排分支 |
| [23_warp_n64](23_warp_n64.md) | m06_warp | m05_cta | m03_unroll | humming | -1.31473% | -1.17379% | 归档, 预排分支 |
| [wgmma_persistent](wgmma_persistent.md) | m07_ss | m06_warp | m03_unroll | humming | +31.59165% | +31.59260% | 归档, 预排分支 |
| [stream_k](stream_k.md) | m08_stream | m07_ss | m07_ss | humming | +2.27429% | +2.78306% | 归档, 预排分支 |
| [async_a](async_a.md) | a | p08_pad_b | p08_pad_b | screen | +2.39900% | +2.36240% | 新增 |
| [matrix_b_async_a](matrix_b_async_a.md) | la | async_a | async_a | followup | +1.37384% | +1.37301% | 新增 |
| [wgmma_panel](wgmma_panel.md) | wgmma_panel | p15_next_a | p15_next_a | combo | +30.44385% | +30.50488% | 新增 |
| [grid_312](grid_312.md) | grid_312 | wgmma_panel | wgmma_panel | schedule | +4.02483% | +4.31892% | 新增 |
| [stream_64](stream_64.md) | stream_64 | grid_312 | grid_312 | limits | +2.63452% | +2.27553% | 新增 |

原 25 版外另有 [wgmma_wide](../intermediate/wgmma_wide.md), [预排分支与现行路线的直接对照](../reselection/README.md).
