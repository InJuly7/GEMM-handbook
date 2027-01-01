# H20-3e 上的 FP16 HGEMM 分解实测

M/N/K = 4096/8192/8192。每项对比 cuBLAS FP32 参考的全部 33,554,432 个输出。整数完全一致，随机输入要求相对 L2 ≤ 2%。表中 23 项均通过。

每个耗时取三轮共 21 个批均值的中位数。倍速为直接父项耗时除以本项耗时。距终点按随机耗时计算，正值表示更慢。**通过**指两组输入的两次独立配对降幅均超过三轮测出的波动，父项未过的分支在本地通过也不跨接主线。

点击实现查看实际编译入口，点击判定查看逐轮数据。[返回结论](README.md) · [相邻配置改动](../../../../tools/legacy/SM90/variants.py) · [全部数据](../../../../../../codex-output/humming-steps/)

## 从现有最快实现对齐布局和调度

| 编译入口 | 直接父项 | 策略 | 整数 ms | 倍速 | 随机 ms | 倍速 | 距终点 | 性能判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| [register_reuse](../../../../../../codex-output/humming-steps/src/register_reuse/entry.cu) | — | — | 6.1889 | — | 6.1887 | — | +56.94% | 起点 |
| [linear_grid](../../../../../../codex-output/humming-steps/src/linear_grid/entry.cu) | register_reuse | [block-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/block_swizzle.cu) | 6.1885 | 1.0001× | 6.1907 | 0.9997× | +56.99% | [未过](../../../../../../codex-output/humming-steps/edges/register_reuse-linear_grid.txt) |
| [linear_warp](../../../../../../codex-output/humming-steps/src/linear_warp/entry.cu) | linear_grid | [warp-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/warp_swizzle.cu) | 6.1886 | 1.0000× | 6.1559 | 1.0057× | +56.11% | [未过](../../../../../../codex-output/humming-steps/edges/linear_grid-linear_warp.txt) |
| [flat_weight](../../../../../../codex-output/humming-steps/src/flat_weight/entry.cu) | linear_warp | [layout-transform](../../../../../../third-party/kernel-opt-handbook/kernels/memory/layout_transform.cu) | 6.1606 | 1.0045× | 6.1110 | 1.0073× | +54.97% | [未过](../../../../../../codex-output/humming-steps/edges/linear_warp-flat_weight.txt) |
| [persistent](../../../../../../codex-output/humming-steps/src/persistent/entry.cu) | flat_weight | [persistent-scheduling](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/persistent_scheduling.cu) | 6.1060 | 1.0089× | 6.0602 | 1.0084× | +53.68% | [通过](../../../../../../codex-output/humming-steps/edges/flat_weight-persistent.txt) |
| [prefetch_256](../../../../../../codex-output/humming-steps/src/prefetch_256/entry.cu) | persistent | [cache-policy](../../../../../../third-party/kernel-opt-handbook/kernels/memory/cache_policy.cu) | 6.1058 | 1.0000× | 6.0597 | 1.0001× | +53.67% | [未过](../../../../../../codex-output/humming-steps/edges/persistent-prefetch_256.txt) |

## 沿 Humming 代码路径恢复目标配置

| 编译入口 | 直接父项 | 策略 | 整数 ms | 倍速 | 随机 ms | 倍速 | 距终点 | 性能判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| [humming_mma](../../../../../../codex-output/humming-steps/src/humming_mma/kernel.cu) | prefetch_256 | — | 5.9602 | 1.0244× | 5.9153 | 1.0244× | +50.01% | 框架对照 |
| [wide_cta](../../../../../../codex-output/humming-steps/src/wide_cta/kernel.cu) | humming_mma | [cta-tiling](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/cta_tiling.cu) | 6.0443 | 0.9861× | 6.0007 | 0.9858× | +52.17% | [未过](../../../../../../codex-output/humming-steps/edges/humming_mma-wide_cta.txt) |
| [wide_warp](../../../../../../codex-output/humming-steps/src/wide_warp/kernel.cu) | wide_cta | [warp-mma-tiling](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/warp_mma_tiling.cu) | 6.0237 | 1.0034× | 5.9789 | 1.0037× | +51.62% | [未过](../../../../../../codex-output/humming-steps/edges/wide_cta-wide_warp.txt) |
| [wgmma](../../../../../../codex-output/humming-steps/src/wgmma/kernel.cu) | wide_warp | [tensor-core-dispatch](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) | 4.0422 | 1.4902× | 4.0578 | 1.4734× | +2.90% | [通过](../../../../../../codex-output/humming-steps/edges/wide_warp-wgmma.txt) |
| [tma_a](../../../../../../codex-output/humming-steps/src/tma_a/kernel.cu) | wgmma | [tma-load](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tma_load.cu) | 4.0760 | 0.9917× | 4.0906 | 0.9920× | +3.73% | [未过](../../../../../../codex-output/humming-steps/edges/wgmma-tma_a.txt) |
| [tma_b](../../../../../../codex-output/humming-steps/src/tma_b/kernel.cu) | tma_a | [tma-load](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tma_load.cu) | 4.1194 | 0.9895× | 4.1340 | 0.9895× | +4.83% | [未过](../../../../../../codex-output/humming-steps/edges/tma_a-tma_b.txt) |
| [tma_scale](../../../../../../codex-output/humming-steps/src/tma_scale/kernel.cu) | tma_b | [tma-load](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tma_load.cu) | 4.0835 | 1.0088× | 4.1027 | 1.0076× | +4.04% | [未过](../../../../../../codex-output/humming-steps/edges/tma_b-tma_scale.txt) |
| [tma_store](../../../../../../codex-output/humming-steps/src/tma_store/kernel.cu) | tma_scale | [tma-store](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tma_store.cu) | 4.1166 | 0.9920× | 4.1328 | 0.9927× | +4.80% | [未过](../../../../../../codex-output/humming-steps/edges/tma_scale-tma_store.txt) |
| [warp_specialized](../../../../../../codex-output/humming-steps/src/warp_specialized/kernel.cu) | tma_store | [warp-specialization](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/warp_specialization.cu) | 4.1314 | 0.9964× | 4.1457 | 0.9969× | +5.13% | [未过](../../../../../../codex-output/humming-steps/edges/tma_store-warp_specialized.txt) |
| [grouped_raster](../../../../../../codex-output/humming-steps/src/grouped_raster/kernel.cu) | warp_specialized | [block-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/block_swizzle.cu) | 4.1149 | 1.0040× | 4.1303 | 1.0037× | +4.74% | [未过](../../../../../../codex-output/humming-steps/edges/warp_specialized-grouped_raster.txt) |
| [humming](../../../../../../codex-output/humming-steps/src/humming/kernel.cu) | grouped_raster | [work-partition](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/work_partition.cu) | 3.9280 | 1.0476× | 3.9434 | 1.0474× | +0.00% | [通过](../../../../../../codex-output/humming-steps/edges/grouped_raster-humming.txt) |

## 改变引入顺序的交叉对照

| 编译入口 | 直接父项 | 策略 | 整数 ms | 倍速 | 随机 ms | 倍速 | 距终点 | 性能判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| [square_wgmma](../../../../../../codex-output/humming-steps/src/square_wgmma/kernel.cu) | humming_mma | [tensor-core-dispatch](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) | 4.0272 | 1.4800× | 4.0436 | 1.4629× | +2.54% | [通过](../../../../../../codex-output/humming-steps/edges/humming_mma-square_wgmma.txt) |
| [thin_wgmma](../../../../../../codex-output/humming-steps/src/thin_wgmma/kernel.cu) | square_wgmma | [cta-tiling](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/cta_tiling.cu) | 4.0308 | 0.9991× | 4.0447 | 0.9997× | +2.57% | [未过](../../../../../../codex-output/humming-steps/edges/square_wgmma-thin_wgmma.txt) |
| [stream_first](../../../../../../codex-output/humming-steps/src/stream_first/kernel.cu) | wgmma | [work-partition](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/work_partition.cu) | 4.0705 | 0.9931× | 4.0889 | 0.9924× | +3.69% | [未过](../../../../../../codex-output/humming-steps/edges/wgmma-stream_first.txt) |
| [stream_raster](../../../../../../codex-output/humming-steps/src/stream_raster/kernel.cu) | stream_first | [block-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/block_swizzle.cu) | 4.0726 | 0.9995× | 4.0896 | 0.9998× | +3.71% | [未过](../../../../../../codex-output/humming-steps/edges/stream_first-stream_raster.txt) |
| [square_stream](../../../../../../codex-output/humming-steps/src/square_stream/kernel.cu) | square_wgmma | [work-partition](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/work_partition.cu) | 3.9032 | 1.0318× | 3.9192 | 1.0317× | -0.61% | [通过](../../../../../../codex-output/humming-steps/edges/square_wgmma-square_stream.txt) |
| [thin_stream](../../../../../../codex-output/humming-steps/src/thin_stream/kernel.cu) | square_stream | [cta-tiling](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/cta_tiling.cu) | 3.9007 | 1.0006× | 3.9126 | 1.0017× | -0.78% | [未过](../../../../../../codex-output/humming-steps/edges/square_stream-thin_stream.txt) |

## 随机输入的波动和精度

| 实现 | 批均值范围 ms | TFLOP/s | 最大相对 L2 |
|---|---:|---:|---:|
| register_reuse | 6.1377–6.1954 | 88.83 | 0.3318% |
| linear_grid | 6.1418–6.1918 | 88.80 | 0.3318% |
| linear_warp | 6.1408–6.1925 | 89.31 | 0.3318% |
| flat_weight | 6.1100–6.1620 | 89.96 | 0.3318% |
| persistent | 6.0587–6.1084 | 90.72 | 0.3318% |
| prefetch_256 | 6.0577–6.1085 | 90.72 | 0.3318% |
| humming_mma | 5.9117–5.9628 | 92.94 | 0.3318% |
| wide_cta | 5.9951–6.0465 | 91.61 | 0.3318% |
| wide_warp | 5.9764–6.0265 | 91.95 | 0.3318% |
| wgmma | 4.0271–4.0598 | 135.48 | 0.3318% |
| tma_a | 4.0590–4.1142 | 134.40 | 0.3318% |
| tma_b | 4.0962–4.1509 | 132.98 | 0.3318% |
| tma_scale | 4.0673–4.1145 | 134.00 | 0.3318% |
| tma_store | 4.1002–4.1346 | 133.02 | 0.3318% |
| warp_specialized | 4.1166–4.1487 | 132.61 | 0.3318% |
| grouped_raster | 4.1035–4.1332 | 133.10 | 0.3318% |
| humming | 3.9140–3.9464 | 139.41 | 0.3304% |
| square_wgmma | 4.0128–4.0482 | 135.96 | 0.3318% |
| thin_wgmma | 4.0141–4.0465 | 135.92 | 0.3318% |
| stream_first | 4.0565–4.1037 | 134.45 | 0.3304% |
| stream_raster | 4.0588–4.0922 | 134.43 | 0.3304% |
| square_stream | 3.8881–3.9237 | 140.27 | 0.3304% |
| thin_stream | 3.8830–3.9279 | 140.51 | 0.3304% |
