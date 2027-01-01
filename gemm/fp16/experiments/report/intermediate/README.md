# FP16 原始实验顺序

**历史口径** 前 25 行为改写前的筛选, Humming 源码和报告链接指向[独立 CUDA 版](../standalone/README.md). 旧版代码与报告完整保存在该说明的 before 目录.

[现行主线](../../../mainline/report/README.md) / [独立复测](../mainline/validation.md) / [实验索引](../../MAINLINE.md)

归档版本保留源码, 采样 ID 与原始单步报告. 每版按最近的保留基线重新筛选. 表中保留基线为分步前的初筛基线. 原始 G 仅对应直接基线. 当时第 17 版缺少相邻配对, 现已[补测 next_a 到 mma_prepacked](../mainline/mma_prepacked.md). 所有 G 都是配对节时, 正值表示加速.

| 报告 / 源码 | ID | 原始直接基线 | 原始 G | 保留基线 | 重配 G | 新输入 G | 去向 | 证据 |
|---|---|---|---:|---|---:|---:|---|
| [thread_tile_4x8](../../../mainline/report/thread_tile_4x8.md) / [代码](../../../mainline/thread_tile_4x8.cu) | p00_thread4 | - | - | - | - | - | 起点 | [配对](../mainline/thread_tile_4x8.md) |
| [thread_tile_8x8](../../../mainline/report/thread_tile_8x8.md) / [代码](../../../mainline/thread_tile_8x8.cu) | p01_thread8 | [thread_tile_4x8](../../../mainline/report/thread_tile_4x8.md) | +4.81198% | [thread_tile_4x8](../../../mainline/report/thread_tile_4x8.md) | +4.81198% | +4.82574% | 保留 | [配对](../mainline/thread_tile_8x8.md) |
| [stage_a](../../../mainline/report/stage_a.md) / [代码](../../../mainline/stage_a.cu) | p02_stage_a | [thread_tile_8x8](../../../mainline/report/thread_tile_8x8.md) | +59.87783% | [thread_tile_8x8](../../../mainline/report/thread_tile_8x8.md) | +59.87783% | +59.85099% | 保留 | [配对](../mainline/stage_a.md) |
| [stage_b](../../../mainline/report/stage_b.md) / [代码](../../../mainline/stage_b.cu) | p03_stage_b | [stage_a](../../../mainline/report/stage_a.md) | +8.89216% | [stage_a](../../../mainline/report/stage_a.md) | +8.89216% | +8.94259% | 保留 | [配对](../mainline/stage_b.md) |
| [vector_a](../../../mainline/report/vector_a.md) / [代码](../../../mainline/vector_a.cu) | p04_vector_a | [stage_b](../../../mainline/report/stage_b.md) | +6.37538% | [stage_b](../../../mainline/report/stage_b.md) | +6.37538% | +6.38832% | 保留 | [配对](../mainline/vector_a.md) |
| [vector_b](../../../mainline/report/vector_b.md) / [代码](../../../mainline/vector_b.cu) | p05_vector_b | [vector_a](../../../mainline/report/vector_a.md) | +5.50267% | [vector_a](../../../mainline/report/vector_a.md) | +5.50267% | +5.52664% | 保留 | [配对](../mainline/vector_b.md) |
| [mma](../../../mainline/report/mma.md) / [代码](../../../mainline/mma.cu) | p06_mma | [vector_b](../../../mainline/report/vector_b.md) | +54.45526% | [vector_b](../../../mainline/report/vector_b.md) | +54.45526% | +54.82809% | 保留 | [配对](../mainline/mma.md) |
| [ldmatrix_a](../../../mainline/report/ldmatrix_a.md) / [代码](../../../mainline/ldmatrix_a.cu) | p07_ld_a | [mma](../../../mainline/report/mma.md) | +6.15089% | [mma](../../../mainline/report/mma.md) | +6.15089% | +6.12416% | 保留 | [配对](../mainline/ldmatrix_a.md) |
| [pad_b](../../../mainline/report/pad_b.md) / [代码](../../../mainline/pad_b.cu) | p08_pad_b | [ldmatrix_a](../../../mainline/report/ldmatrix_a.md) | +18.93877% | [ldmatrix_a](../../../mainline/report/ldmatrix_a.md) | +18.93877% | +19.03998% | 保留 | [配对](../mainline/pad_b.md) |
| [10_ld_b](10_ld_b.md) / [代码](../../src/intermediate/10_ld_b.cu) | p09_ld_b | [pad_b](../../../mainline/report/pad_b.md) | -4.66279% | [pad_b](../../../mainline/report/pad_b.md) | -4.66279% | -4.87442% | 归档, 历史未过线 | [配对](../mainline/10_ld_b.md) |
| [11_xor_a](11_xor_a.md) / [代码](../../src/intermediate/11_xor_a.cu) | p10_xor_a | [10_ld_b](10_ld_b.md) | +2.72768% | [pad_b](../../../mainline/report/pad_b.md) | -1.80793% | -2.01327% | 归档, 历史未过线 | [配对](../mainline/11_xor_a.md) |
| [12_async_b](12_async_b.md) / [代码](../../src/intermediate/12_async_b.cu) | p11_async_b | [11_xor_a](11_xor_a.md) | +2.78371% | [pad_b](../../../mainline/report/pad_b.md) | +1.02609% | +0.90692% | 归档, 复测未过线 | [配对](../mainline/12_async_b.md) |
| [dual_async](../../../mainline/report/dual_async.md) / [代码](../../../mainline/dual_async.cu) | p12_async_a | [12_async_b](12_async_b.md) | +6.25279% | [pad_b](../../../mainline/report/pad_b.md) | +7.21476% | +7.10412% | 保留 | [配对](../mainline/dual_async.md) |
| [14_slots](14_slots.md) / [代码](../../src/intermediate/14_slots.cu) | p13_slots | [dual_async](../../../mainline/report/dual_async.md) | -3.13571% | [dual_async](../../../mainline/report/dual_async.md) | -3.13571% | -3.23824% | 归档, 历史未过线 | [配对](../mainline/14_slots.md) |
| [15_pingpong](15_pingpong.md) / [代码](../../src/intermediate/15_pingpong.cu) | p14_pingpong | [14_slots](14_slots.md) | +0.42962% | [dual_async](../../../mainline/report/dual_async.md) | -2.69258% | -2.68578% | 归档, 历史未过线 | [配对](../mainline/15_pingpong.md) |
| [next_a](../../../mainline/report/next_a.md) / [代码](../../../mainline/next_a.cu) | p15_next_a | [15_pingpong](15_pingpong.md) | +7.77440% | [dual_async](../../../mainline/report/dual_async.md) | +5.29115% | +5.28996% | 保留 | [配对](../mainline/next_a.md) |
| [mma_prepacked](mma_prepacked.md) / [代码](../../src/intermediate/mma_prepacked.cu) | m00_base | - | - | - | - | - | 归档, 历史批首, [失败配对](../mainline/mma_prepacked.md) | [配对](../mainline/mma_prepacked.md) |
| [18_flat_b](18_flat_b.md) / [代码](../../src/intermediate/18_flat_b.cu) | m01_flat | [mma_prepacked](mma_prepacked.md) | +0.84882% | [mma_prepacked](mma_prepacked.md) | +0.84882% | +0.72788% | 归档, 预排分支 | [配对](../mainline/18_flat_b.md) |
| [19_three_stages](19_three_stages.md) / [代码](../../src/intermediate/19_three_stages.cu) | m02_ring | [18_flat_b](18_flat_b.md) | -0.03135% | [mma_prepacked](mma_prepacked.md) | +0.81772% | +0.72753% | 归档, 预排分支 | [配对](../mainline/19_three_stages.md) |
| [consumer_unroll](consumer_unroll.md) / [代码](../../src/intermediate/consumer_unroll.cu) | m03_unroll | [19_three_stages](19_three_stages.md) | +1.74393% | [mma_prepacked](mma_prepacked.md) | +2.54745% | +2.46143% | 归档, 预排分支 | [配对](../mainline/consumer_unroll.md) |
| [21_persistent](21_persistent.md) / [代码](../../src/intermediate/21_persistent.cu) | m04_persistent | [consumer_unroll](consumer_unroll.md) | -0.43927% | [consumer_unroll](consumer_unroll.md) | -0.43927% | -0.34208% | 归档, 预排分支 | [配对](../mainline/21_persistent.md) |
| [22_cta_64x256](22_cta_64x256.md) / [代码](../../src/intermediate/22_cta_64x256.cu) | m05_cta | [21_persistent](21_persistent.md) | -2.58837% | [consumer_unroll](consumer_unroll.md) | -3.03895% | -2.69086% | 归档, 预排分支 | [配对](../mainline/22_cta_64x256.md) |
| [23_warp_n64](23_warp_n64.md) / [代码](../../src/intermediate/23_warp_n64.cu) | m06_warp | [22_cta_64x256](22_cta_64x256.md) | +1.67304% | [consumer_unroll](consumer_unroll.md) | -1.31473% | -1.17379% | 归档, 预排分支 | [配对](../mainline/23_warp_n64.md) |
| [wgmma_persistent](wgmma_persistent.md) / [代码](../../src/intermediate/wgmma_persistent.cu) | m07_ss | [23_warp_n64](23_warp_n64.md) | +32.47935% | [consumer_unroll](consumer_unroll.md) | +31.59165% | +31.59260% | 归档, 预排分支 | [配对](../mainline/wgmma_persistent.md) |
| [stream_k](stream_k.md) / [代码](../../src/intermediate/stream_k.cu) | m08_stream | [wgmma_persistent](wgmma_persistent.md) | +2.27429% | [wgmma_persistent](wgmma_persistent.md) | +2.27429% | +2.78306% | 归档, 预排分支 | [配对](../mainline/stream_k.md) |

原 25 版外另有 [wgmma_wide](../intermediate/wgmma_wide.md), [预排分支与现行路线的直接对照](../reselection/README.md).
