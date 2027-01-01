# FP16 GEMM

| Kernel | 上一版 (基线) | 配对加速比 |
|---|---|---:|
| [thread_tile_4x8](thread_tile_4x8.cu) / [报告](report/thread_tile_4x8.md) | 起点 | - |
| [thread_tile_8x8](thread_tile_8x8.cu) / [报告](report/thread_tile_8x8.md) | thread_tile_4x8 | 1.051x |
| [stage_a](stage_a.cu) / [报告](report/stage_a.md) | thread_tile_8x8 | 2.492x |
| [stage_b](stage_b.cu) / [报告](report/stage_b.md) | stage_a | 1.098x |
| [vector_a](vector_a.cu) / [报告](report/vector_a.md) | stage_b | 1.068x |
| [vector_b](vector_b.cu) / [报告](report/vector_b.md) | vector_a | 1.058x |
| [mma](mma.cu) / [报告](report/mma.md) | vector_b | 2.196x |
| [ldmatrix_a](ldmatrix_a.cu) / [报告](report/ldmatrix_a.md) | mma | 1.066x |
| [pad_b](pad_b.cu) / [报告](report/pad_b.md) | ldmatrix_a | 1.234x |
| [async_a](async_a.cu) / [报告](report/async_a.md) | pad_b | 1.025x |
| [matrix_b_async_a](matrix_b_async_a.cu) / [报告](report/matrix_b_async_a.md) | async_a | 1.014x |
| [dual_async](dual_async.cu) / [报告](report/dual_async.md) | matrix_b_async_a | 1.036x |
| [next_a](next_a.cu) / [报告](report/next_a.md) | dual_async | 1.056x |
| [mma_prepacked](mma_prepacked.cu) / [报告](report/mma_prepacked.md) | next_a | 0.850x |
| [consumer_unroll](consumer_unroll.cu) / [报告](report/consumer_unroll.md) | mma_prepacked | 1.190x |
| [wgmma_wide](wgmma_wide.cu) / [报告](report/wgmma_wide.md) | consumer_unroll | 1.428x |
| [wgmma_persistent](wgmma_persistent.cu) / [报告](report/wgmma_persistent.md) | wgmma_wide | 1.028x |
| [stream_k](stream_k.cu) / [报告](report/stream_k.md) | wgmma_persistent | 1.022x |

[next_a 到 mma_prepacked](report/mma_prepacked.md) 是实现切换, 实测回退, 未通过性能准入.

[计时口径](report/README.md) / [优化点核验](../experiments/report/steps/README.md)
