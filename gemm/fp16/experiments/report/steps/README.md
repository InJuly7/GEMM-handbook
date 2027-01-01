# FP16 主线逐步核验

除单独配对的实现切换外, Humming 优化步使用[单文件版计时与复测](../standalone/README.md). 下方方形分支的 0.63570% 只对应旧模板版.

[主线](../../../mainline/README.md) / [顺序与变量](../../../tools/route.json) / [源码校验](../../../tools/audit_route.py) / [初筛复测](../mainline/validation.md) / [历史消融与编译限制](history.md) / [批均值与计数](measurements.json)

按能独立改变的变量计数. 同一技术在 A 和 B 上分别计, 同名预取也分开计. 线程分块改变后随之调整 CTA 覆盖范围, warp 分块改变后按固定 CTA 面积调整线程数. 地址配对, 指令所需的布局与同步随实现一起改变. 优化步从两份源码提取特征, 再与 kernel-opt-handbook 条目核对. 实现切换不计优化点.

| 基线 | 实现 | 点数 | 变量与手册 |
|---|---|---:|---|
| 起点 | [thread_tile_4x8](../../../mainline/thread_tile_4x8.cu) | 0 | - |
| thread_tile_4x8 | [thread_tile_8x8](../../../mainline/thread_tile_8x8.cu) | 1 | thread-m [thread-tiling](../../../../../third-party/kernel-opt-handbook/kernels/parallel/thread_tiling.cu) |
| thread_tile_8x8 | [stage_a](../../../mainline/stage_a.cu) | 1 | stage-a [shared-memory-staging](../../../../../third-party/kernel-opt-handbook/kernels/memory/shared_memory_staging.cu) |
| stage_a | [stage_b](../../../mainline/stage_b.cu) | 1 | stage-b [shared-memory-staging](../../../../../third-party/kernel-opt-handbook/kernels/memory/shared_memory_staging.cu) |
| stage_b | [vector_a](../../../mainline/vector_a.cu) | 1 | vector-a [vectorized-load-store](../../../../../third-party/kernel-opt-handbook/kernels/memory/vectorized_load_store.cu) |
| vector_a | [vector_b](../../../mainline/vector_b.cu) | 1 | vector-b [vectorized-load-store](../../../../../third-party/kernel-opt-handbook/kernels/memory/vectorized_load_store.cu) |
| vector_b | [mma](../../../mainline/mma.cu) | 1 | mma [tensor-core-dispatch](../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) |
| mma | [ldmatrix_a](../../../mainline/ldmatrix_a.cu) | 1 | ld-a [matrix-fragment-load](../../../../../third-party/kernel-opt-handbook/kernels/architecture/matrix_fragment_load.cu) |
| ldmatrix_a | [pad_b](../../../mainline/pad_b.cu) | 1 | pad-b [smem-padding](../../../../../third-party/kernel-opt-handbook/kernels/memory/smem_padding.cu) |
| pad_b | [async_a](../../../mainline/async_a.cu) | 1 | async-a [async-copy](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/async_copy.cu) |
| async_a | [matrix_b_async_a](../../../mainline/matrix_b_async_a.cu) | 1 | ld-b [matrix-fragment-load](../../../../../third-party/kernel-opt-handbook/kernels/architecture/matrix_fragment_load.cu) |
| matrix_b_async_a | [dual_async](../../../mainline/dual_async.cu) | 2 | xor-a [smem-swizzle](../../../../../third-party/kernel-opt-handbook/kernels/memory/smem_swizzle.cu) + async-b [async-copy](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/async_copy.cu) |
| dual_async | [next_a](../../../mainline/next_a.cu) | 3 | slots2 [smem-double-buffer](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/smem_double_buffer.cu) + lookahead [software-prefetch](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/software_prefetch.cu) + next-a [software-prefetch](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/software_prefetch.cu) |
| next_a | [mma_prepacked](../../../mainline/mma_prepacked.cu) | - | [实现切换, 未过线](../mainline/mma_prepacked.md) |
| mma_prepacked | [consumer_unroll](../../../mainline/consumer_unroll.cu) | 3 | flat-b [layout-transform](../../../../../third-party/kernel-opt-handbook/kernels/memory/layout_transform.cu) + stages [multistage-pipeline](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/multistage_pipeline.cu) + unroll-consumer [loop-unroll](../../../../../third-party/kernel-opt-handbook/kernels/instruction/loop_unroll.cu) |
| consumer_unroll | [wgmma_wide](../../../mainline/wgmma_wide.cu) | 3 | cta [cta-tiling](../../../../../third-party/kernel-opt-handbook/kernels/parallel/cta_tiling.cu) + warp [warp-mma-tiling](../../../../../third-party/kernel-opt-handbook/kernels/parallel/warp_mma_tiling.cu) + ss [tensor-core-dispatch](../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) |
| wgmma_wide | [wgmma_persistent](../../../mainline/wgmma_persistent.cu) | 1 | persistent [persistent-scheduling](../../../../../third-party/kernel-opt-handbook/kernels/pipeline/persistent_scheduling.cu) |
| wgmma_persistent | [stream_k](../../../mainline/stream_k.cu) | 1 | work [work-partition](../../../../../third-party/kernel-opt-handbook/kernels/parallel/work_partition.cu) |

## next_a 到 mma_prepacked

两版同卡配对, 实现切换未通过性能准入. [输入、计时范围及证据](../mainline/mma_prepacked.md).

### next_a -> mma_prepacked

实现切换, 未通过性能准入. 配对加速比 0.8504x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| primary | uniform | 6015.787 / 7073.952 | 6013.899 / 7071.968 | -17.58980% / -17.59373% | -17.59176% | 0.20156% | 1.00000% |
| primary | integer | 6012.960 / 7074.816 | 6012.682 / 7071.872 | -17.65946% / -17.61593% | -17.63769% | 0.06714% | - |
| confirm | uniform | 6015.392 / 7076.981 | 6014.603 / 7071.701 | -17.64788% / -17.57552% | -17.61170% | 0.08093% | 1.00000% |
| confirm | integer | 6012.501 / 7067.883 | 6011.744 / 7073.621 | -17.55313% / -17.66338% | -17.60825% | 0.00532% | - |

## 两处拆分

- pad_b 后先只异步搬运 A, 再让 B 用转置矩阵加载. 其后仅改 A 的 XOR 回退, 仅改 B 异步节时 0.638%, 两者合用才通过. [单项与消融](../../../mainline/report/matrix_b_async_a.md).
- consumer_unroll 后沿用 [c01_no_grid](../controls/c01_no_grid.md) 的计算代码, 同时切换 CTA, warp 和 WGMMA SS. 再单独将网格改为常驻, 最后只开启 Stream-K. 选择宽块是为保持 Humming 终点, [方形分支](../mainline/validation.md) 启用同款 Stream-K 后相对终点仅节时 0.63570%. 不能由此推断宽块普遍更优.

## LeetCUDA 配对与旧模板版记录

H20-3e GPU 7, CUDA 12.8, sm_90a. 与 cuBLAS FP32 累加比较, uniform 相对 L2 不超过 0.02, integer 逐项相等. screen 和 followup 用原始输入, confirm 替换为 0x42abf571 和 0xb6de9307 后重编译并核对目标 SASS. 每序独立进程, CUDA Event 预热 5 次, 7 批各 3 次. N 为两版各自 A/A 逆序中位数相对正序的偏差绝对值的最大值. 主测两序各自节时超过 N 且均值 G 至少 max(1%, 2N). 保护组任一序回退超过自身 N 需复测. 两轮分别判定.

原始日志与 NCU 在本机 `codex-output/fp16-semantic-QkIBLEPH/lab/`, 各批见 `<批次>/timed/`, 计数见 `ncu-kda/` 和 `ablation-kda/`. NCU 与正常计时分离. 原有报告的详细指标沿用原采集. 补采用于新版本和新对照, PC 等待以全部样本为分母. 补丁 x 为仅 XOR, b 为仅异步 B, xa 和 ab 从 async_a 出发, xla 和 lab 从 matrix_b_async_a 出发, xab 为额外反向消融. 在仓库根目录按补丁首行选源码, 用 `patch -p0 -o <输出文件> < <补丁>` 重建到独立目录.

### pad_b -> async_a

实测标识 `pad` -> `a`. [采样范围和源码](../steps/README.md) / [原始批均值](../steps/measurements.json)

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| screen | uniform | 6782.027 / 6617.995 | 6779.179 / 6617.877 | +2.41863% / +2.37937% | +2.39900% | 0.04185% | 1.00000% |
| screen | integer | 6776.960 / 6611.723 | 6771.189 / 6610.346 | +2.43822% / +2.37540% | +2.40681% | 0.04919% | - |
| confirm | uniform | 6777.355 / 6615.893 | 6776.811 / 6618.069 | +2.38237% / +2.34243% | +2.36240% | 0.02726% | 1.00000% |
| confirm | integer | 6773.098 / 6611.819 | 6773.248 / 6614.133 | +2.38117% / +2.34917% | +2.36517% | 0.06158% | - |

### async_a -> matrix_b_async_a

实测标识 `a` -> `la`. [采样范围和源码](../steps/README.md) / [原始批均值](../steps/measurements.json)

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| followup | uniform | 6612.587 / 6525.024 | 6615.147 / 6520.981 | +1.32419% / +1.42349% | +1.37384% | 0.02418% | 1.00000% |
| followup | integer | 6608.971 / 6524.822 | 6610.965 / 6524.907 | +1.27325% / +1.30175% | +1.28750% | 0.02226% | - |
| confirm | uniform | 6615.893 / 6531.307 | 6618.069 / 6520.949 | +1.27853% / +1.46750% | +1.37301% | 0.05135% | 1.00000% |
| confirm | integer | 6611.819 / 6522.624 | 6614.133 / 6522.933 | +1.34902% / +1.37887% | +1.36394% | 0.06158% | - |

### matrix_b_async_a -> dual_async

实测标识 `la` -> `dual`. [采样范围和源码](../steps/README.md) / [原始批均值](../steps/measurements.json)

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| followup | uniform | 6525.024 / 6295.115 | 6520.981 / 6295.595 | +3.52350% / +3.45632% | +3.48991% | 0.02418% | 1.00000% |
| followup | integer | 6524.822 / 6293.205 | 6524.907 / 6292.800 | +3.54978% / +3.55725% | +3.55351% | 0.01864% | - |
| confirm | uniform | 6531.307 / 6296.096 | 6520.949 / 6294.560 | +3.60129% / +3.47172% | +3.53650% | 0.05135% | 1.00000% |
| confirm | integer | 6522.624 / 6292.448 | 6522.933 / 6294.411 | +3.52889% / +3.50336% | +3.51612% | 0.06050% | - |
