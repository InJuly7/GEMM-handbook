# FP16 GEMM / 4096x8192x8192 / 主线

[next_a 到 mma_prepacked](../../experiments/report/mainline/mma_prepacked.md) 在同一卡上单独配对. 后续 Humming 实现使用[独立 CUDA 版实测](../../experiments/report/standalone/README.md). 模板版初筛另存.

H20-3e, FP16 输入, 累加与输出. 主测均匀随机, 小整数保护. 只计 GEMM 和内部归约, 不计权重预排. 唯一的起点为 thread_tile_4x8. 17 个相邻比较中, 16 步通过性能准入, 1 步为保留的实现切换.

每行只与上一版配对. G 为正逆序各自节时率的均值, 加速比为 1 / (1 - G). 耗时取该版本采集时两序 14 批合并中位数, 跨批展示值不能直接相除. 复测使用重编译和新输入.

| 报告与源码 | 基线 | 本步技术 | us | 耗时占基线 | 加速比 | G | 复测 G | 点数 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [thread_tile_4x8](thread_tile_4x8.md) / [代码](../thread_tile_4x8.cu) | 起点 | SIMT 每线程 4x8 | 64126.1 | - | - | - | - | 0 |
| [thread_tile_8x8](thread_tile_8x8.md) / [代码](../thread_tile_8x8.cu) | [thread_tile_4x8](thread_tile_4x8.md) | 每线程 8x8 | 61040.4 | 95.19% | 1.051x | +4.81198% | +4.82574% | 1 |
| [stage_a](stage_a.md) / [代码](../stage_a.cu) | [thread_tile_8x8](thread_tile_8x8.md) | CTA 共用 A | 24489.2 | 40.12% | 2.492x | +59.87783% | +59.85099% | 1 |
| [stage_b](stage_b.md) / [代码](../stage_b.cu) | [stage_a](stage_a.md) | CTA 共用 B | 22314.3 | 91.11% | 1.098x | +8.89216% | +8.94259% | 1 |
| [vector_a](vector_a.md) / [代码](../vector_a.cu) | [stage_b](stage_b.md) | A 向量搬运 | 20890.4 | 93.62% | 1.068x | +6.37538% | +6.38832% | 1 |
| [vector_b](vector_b.md) / [代码](../vector_b.cu) | [vector_a](vector_a.md) | B 向量搬运 | 19740.6 | 94.50% | 1.058x | +5.50267% | +5.52664% | 1 |
| [mma](mma.md) / [代码](../mma.cu) | [vector_b](vector_b.md) | warp 级 MMA | 8990.9 | 45.54% | 2.196x | +54.45526% | +54.82809% | 1 |
| [ldmatrix_a](ldmatrix_a.md) / [代码](../ldmatrix_a.cu) | [mma](mma.md) | A 的矩阵片段加载 | 8437.9 | 93.85% | 1.066x | +6.15089% | +6.12416% | 1 |
| [pad_b](pad_b.md) / [代码](../pad_b.cu) | [ldmatrix_a](ldmatrix_a.md) | B 共享行距填充 | 6840.2 | 81.06% | 1.234x | +18.93877% | +19.03998% | 1 |
| [async_a](async_a.md) / [代码](../async_a.cu) | [pad_b](pad_b.md) | 只异步搬运 A | 6617.9 | 97.60% | 1.025x | +2.39900% | +2.36240% | 1 |
| [matrix_b_async_a](matrix_b_async_a.md) / [代码](../matrix_b_async_a.cu) | [async_a](async_a.md) | B 转置矩阵加载 | 6522.6 | 98.63% | 1.014x | +1.37384% | +1.37301% | 1 |
| [dual_async](dual_async.md) / [代码](../dual_async.cu) | [matrix_b_async_a](matrix_b_async_a.md) | A 的 XOR 与 B 异步搬运 | 6347.3 | 96.51% | 1.036x | +3.48991% | +3.53650% | 2 |
| [next_a](next_a.md) / [代码](../next_a.cu) | [dual_async](dual_async.md) | 双槽重叠与 A 首片预取 | 6013.9 | 94.71% | 1.056x | +5.29115% | +5.28996% | 3 |
| [mma_prepacked](mma_prepacked.md) / [代码](../mma_prepacked.cu) | [next_a](next_a.md) | 切换到预排 B 的 MMA (回退) | 7073.5 | 117.59% | 0.850x | -17.59176% | -17.61170% | - |
| [consumer_unroll](consumer_unroll.md) / [代码](../consumer_unroll.cu) | [mma_prepacked](mma_prepacked.md) | B 分组预排, 三级流水与消费展开 | 5956.2 | 84.04% | 1.190x | +15.95891% | +16.25206% | 3 |
| [wgmma_wide](wgmma_wide.md) / [代码](../wgmma_wide.cu) | [consumer_unroll](consumer_unroll.md) | 宽 CTA, 宽 warp 与 WGMMA SS | 4172.2 | 70.04% | 1.428x | +29.95645% | +29.90124% | 3 |
| [wgmma_persistent](wgmma_persistent.md) / [代码](../wgmma_persistent.cu) | [wgmma_wide](wgmma_wide.md) | 常驻网格 | 4059.2 | 97.25% | 1.028x | +2.74693% | +2.43520% | 1 |
| [stream_k](stream_k.md) / [代码](../stream_k.cu) | [wgmma_persistent](wgmma_persistent.md) | Stream-K 分摊尾波 | 3969.3 | 97.82% | 1.022x | +2.18195% | +3.13159% | 1 |

[变量核验和补测](../../experiments/report/steps/README.md) / [初筛复测](../../experiments/report/mainline/validation.md) / [原始顺序](../../experiments/report/intermediate/README.md) / [逐版证据](../../experiments/report/mainline/README.md) / [复现](../../README.md#复测) / [指标定义](metrics.md)
