# FP16 HGEMM 分组后复测 · H20-3e

[逐版报告与 NCU 指标](../reports.md) · [SIMT 访存](reports/simt_half2.md) · [Tensor Core](reports/mma.md) · [异步流水](reports/cp_async.md) · [LeetCUDA 原版](reports/leetcuda_hgemm.md)

**26 个实现均通过全量校验。** M/N/K 为 4096/8192/8192，SM80、SM90 均已编译，实测使用 SM90。每次对照 cuBLAS FP32 参考值检查 33,554,432 个输出。小整数要求完全一致，均匀随机输入要求相对 L2 不超过 2%。

耗时为三轮共 21 个批均值的中位数。倍速为父实现耗时除以当前耗时，距原版为随机输入相对 LeetCUDA 原版的耗时差。**性能判定**只针对相邻两项，两组输入的正反两轮降幅都超过各自测得的噪声才通过。点击判定可查看明细。

[运行方法](README.md) · [完整数据](../../../../../../codex-output/sm80-stages/verification.json) · [原始日志](../../../../../../codex-output/sm80-stages/evidence/logs/) · [优化方向与 NCU 证据](report.md)

按[名称对照](../../../../../../codex-output/sm80/kernel-names.json)核对[初次采样](../../../../../../codex-output/sm80/sass.json)、[分组前](../../../../../../codex-output/sm80-headers/sass.json)和[分组后](../../../../../../codex-output/sm80-stages/sass.json)的 kernel 指令编码。两个架构各 26 个实现的哈希均一致。

## SIMT 访存

| 实现 | 父实现 | 本步变化 | 策略 ID | 整数 ms | 整数倍速 | 随机 ms | 随机倍速 | 性能判定 | 距原版 |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| [simt_half2](../../../src/legacy/shared/simt/simt_half2.hpp) | - | 直接加载，half2 FMA | — | 61.1223 | — | 61.1242 | — | 基线 | +886.91% |
| [simt_coalesced](../../../src/legacy/shared/simt/simt_coalesced.hpp) | simt_half2 | 相邻 lane 负责连续 half2 | [coalesced-access](../../../../../../third-party/kernel-opt-handbook/kernels/memory/coalesced_access.cu) | 61.0529 | 1.0011× | 61.0596 | 1.0011× | [未通过](../../../../../../codex-output/sm80-stages/edges/simt_half2-simt_coalesced.txt) | +885.87% |
| [smem_tiling](../../../src/legacy/shared/simt/smem_tiling.hpp) | simt_coalesced | CTA 共用 K=32 | [shared-memory-staging](../../../../../../third-party/kernel-opt-handbook/kernels/memory/shared_memory_staging.cu) | 22.4893 | 2.7148× | 22.4946 | 2.7144× | [通过](../../../../../../codex-output/sm80-stages/edges/simt_coalesced-smem_tiling.txt) | +263.20% |
| [vectorized_copy](../../../src/legacy/shared/simt/vectorized_copy.hpp) | smem_tiling | 每次搬运 16 B | [vectorized-load-store](../../../../../../third-party/kernel-opt-handbook/kernels/memory/vectorized_load_store.cu) | 19.7639 | 1.1379× | 19.7706 | 1.1378× | [通过](../../../../../../codex-output/sm80-stages/edges/smem_tiling-vectorized_copy.txt) | +219.22% |

## Tensor Core 与共享内存布局

| 实现 | 父实现 | 本步变化 | 策略 ID | 整数 ms | 整数倍速 | 随机 ms | 随机倍速 | 性能判定 | 距原版 |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| [mma](../../../src/legacy/shared/tensor_core/mma.hpp) | vectorized_copy | 手动拼片段，MMA | [tensor-core-dispatch](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) | 8.9976 | 2.1966× | 8.9961 | 2.1977× | [通过](../../../../../../codex-output/sm80-stages/edges/vectorized_copy-mma.txt) | +45.25% |
| [ldmatrix](../../../src/legacy/shared/tensor_core/ldmatrix.hpp) | mma | ldmatrix.x4 / x2.trans | [matrix-fragment-load](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/matrix_fragment_load.cu) | 8.9054 | 1.0103× | 8.9070 | 1.0100× | [通过](../../../../../../codex-output/sm80-stages/edges/mma-ldmatrix.txt) | +43.81% |
| [smem_padding](../../../src/legacy/shared/tensor_core/smem_padding.hpp) | ldmatrix | B 行宽 128 → 136 | [smem-padding](../../../../../../third-party/kernel-opt-handbook/kernels/memory/smem_padding.cu) | 7.1615 | 1.2435× | 7.1625 | 1.2435× | [通过](../../../../../../codex-output/sm80-stages/edges/ldmatrix-smem_padding.txt) | +15.65% |
| [smem_swizzle](../../../src/legacy/shared/tensor_core/smem_swizzle.hpp) | smem_padding | A 列 XOR | [smem-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/smem_swizzle.cu) | 6.9676 | 1.0278× | 6.9627 | 1.0287× | [通过](../../../../../../codex-output/sm80-stages/edges/smem_padding-smem_swizzle.txt) | +12.42% |

## 异步流水

| 实现 | 父实现 | 本步变化 | 策略 ID | 整数 ms | 整数倍速 | 随机 ms | 随机倍速 | 性能判定 | 距原版 |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| [cp_async](../../../src/legacy/shared/pipeline/cp_async.hpp) | smem_swizzle | 单级 cp.async.ca | [async-copy](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/async_copy.cu) | 6.3532 | 1.0967× | 6.3554 | 1.0956× | [通过](../../../../../../codex-output/sm80-stages/edges/smem_swizzle-cp_async.txt) | +2.61% |
| [smem_double_buffer](../../../src/legacy/shared/pipeline/smem_double_buffer.hpp) | l2_prefetch | 双级流水 | [smem-double-buffer](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/smem_double_buffer.cu) | 6.6814 | 0.9591× | 6.6838 | 0.9593× | [未通过](../../../../../../codex-output/sm80-stages/edges/l2_prefetch-smem_double_buffer.txt) | +7.92% |
| [multistage_pipeline](../../../src/legacy/shared/pipeline/multistage_pipeline.hpp) | smem_double_buffer | 三级流水 | [multistage-pipeline](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/multistage_pipeline.cu) | 6.5115 | 1.0261× | 6.5131 | 1.0262× | [通过](../../../../../../codex-output/sm80-stages/edges/smem_double_buffer-multistage_pipeline.txt) | +5.16% |
| [single_register_buffer](../../../src/legacy/shared/pipeline/single_register_buffer.hpp) | - | 上游循环，单套寄存器 | — | 6.6568 | — | 6.6569 | — | 对照 | +7.48% |
| [register_double_buffer](../../../src/legacy/shared/pipeline/register_double_buffer.hpp) | single_register_buffer | 双套片段寄存器 | [register-double-buffer](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/register_double_buffer.cu) | 6.2099 | 1.0720× | 6.2117 | 1.0717× | [通过](../../../../../../codex-output/sm80-stages/edges/single_register_buffer-register_double_buffer.txt) | +0.29% |
| [leetcuda_hgemm](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp) | - | LeetCUDA 原版 | — | 6.1910 | — | 6.1935 | — | 原版 | +0.00% |

<details>
<summary>12 个对照实验</summary>

| 实现 | 父实现 | 本步变化 | 策略 ID | 整数 ms | 整数倍速 | 随机 ms | 随机倍速 | 性能判定 | 距原版 |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| [cp_async_cg](../../../src/legacy/shared/experiments/cp_async_cg.hpp) | cp_async | 绕过 L1，改用 .cg | [cache-policy](../../../../../../third-party/kernel-opt-handbook/kernels/memory/cache_policy.cu) | 6.4075 | 0.9915× | 6.4084 | 0.9917× | [未通过](../../../../../../codex-output/sm80-stages/edges/cp_async-cp_async_cg.txt) | +3.47% |
| [l2_prefetch](../../../src/legacy/shared/experiments/l2_prefetch.hpp) | cp_async_cg | 加 L2::128B 提示 | [cache-policy](../../../../../../third-party/kernel-opt-handbook/kernels/memory/cache_policy.cu) | 6.4084 | 0.9999× | 6.4116 | 0.9995× | [未通过](../../../../../../codex-output/sm80-stages/edges/cp_async_cg-l2_prefetch.txt) | +3.52% |
| [warp_swizzle](../../../src/legacy/shared/experiments/warp_swizzle.hpp) | register_double_buffer | warp 蛇形遍历 | [warp-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/warp_swizzle.cu) | 6.1920 | 1.0029× | 6.1938 | 1.0029× | [未通过](../../../../../../codex-output/sm80-stages/edges/register_double_buffer-warp_swizzle.txt) | +0.01% |
| [block_swizzle](../../../src/legacy/shared/experiments/block_swizzle.hpp) | warp_swizzle | CTA 按 2048 列分条 | [block-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/block_swizzle.cu) | 6.2051 | 0.9979× | 6.2072 | 0.9978× | [未通过](../../../../../../codex-output/sm80-stages/edges/warp_swizzle-block_swizzle.txt) | +0.22% |
| [collective_store](../../../src/legacy/shared/experiments/collective_store.hpp) | block_swizzle | shuffle 和 128 位写回 | [collective-store](../../../../../../third-party/kernel-opt-handbook/kernels/memory/collective_store.cu) | 6.1912 | 1.0022× | 6.1937 | 1.0022× | [通过](../../../../../../codex-output/sm80-stages/edges/block_swizzle-collective_store.txt) | +0.00% |
| [register_reuse](../../../src/legacy/shared/experiments/register_reuse.hpp) | collective_store | 写回复用 RA，恢复原版 | [register-reuse](../../../../../../third-party/kernel-opt-handbook/kernels/instruction/register_reuse.cu) | 6.1910 | 1.0000× | 6.1896 | 1.0007× | [未通过](../../../../../../codex-output/sm80-stages/edges/collective_store-register_reuse.txt) | -0.06% |
| [split_commit](../../../src/legacy/shared/experiments/split_commit.hpp) | cp_async | 每 K=16 单独提交等待 | [async-granularity](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/async_granularity.cu) | 6.4382 | 0.9868× | 6.4434 | 0.9863× | [未通过](../../../../../../codex-output/sm80-stages/edges/cp_async-split_commit.txt) | +4.04% |
| [double_buffer_ca](../../../src/legacy/shared/experiments/double_buffer_ca.hpp) | cp_async | .ca 双缓冲 | [smem-double-buffer](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/smem_double_buffer.cu) | 6.5211 | 0.9743× | 6.5239 | 0.9742× | [未通过](../../../../../../codex-output/sm80-stages/edges/cp_async-double_buffer_ca.txt) | +5.34% |
| [multistage_ca](../../../src/legacy/shared/experiments/multistage_ca.hpp) | double_buffer_ca | .ca 三级流水 | [multistage-pipeline](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/multistage_pipeline.cu) | 6.3865 | 1.0211× | 6.3891 | 1.0211× | [通过](../../../../../../codex-output/sm80-stages/edges/double_buffer_ca-multistage_ca.txt) | +3.16% |
| [warp_collective_store](../../../src/legacy/shared/experiments/warp_collective_store.hpp) | warp_swizzle | 先做 shuffle 写回 | [collective-store](../../../../../../third-party/kernel-opt-handbook/kernels/memory/collective_store.cu) | 6.2003 | 0.9987× | 6.2036 | 0.9984× | [未通过](../../../../../../codex-output/sm80-stages/edges/warp_swizzle-warp_collective_store.txt) | +0.16% |
| [warp_no_prefetch_hint](../../../src/legacy/shared/experiments/warp_no_prefetch_hint.hpp) | warp_swizzle | 三级去掉预取提示 | [cache-policy](../../../../../../third-party/kernel-opt-handbook/kernels/memory/cache_policy.cu) | 6.1923 | 1.0000× | 6.1950 | 0.9998× | [未通过](../../../../../../codex-output/sm80-stages/edges/warp_swizzle-warp_no_prefetch_hint.txt) | +0.02% |
| [warp_async_ca](../../../src/legacy/shared/experiments/warp_async_ca.hpp) | warp_no_prefetch_hint | 三级恢复 .ca | [cache-policy](../../../../../../third-party/kernel-opt-handbook/kernels/memory/cache_policy.cu) | 6.2117 | 0.9969× | 6.2149 | 0.9968× | [未通过](../../../../../../codex-output/sm80-stages/edges/warp_no_prefetch_hint-warp_async_ca.txt) | +0.35% |

</details>

<details>
<summary>波动范围与精度</summary>

| 实现 | 整数 ms | 随机 ms | 随机 TFLOP/s | 随机相对 L2 |
|---|---:|---:|---:|---:|
| simt_half2 | 61.0338–61.1311 | 61.0377–61.1391 | 8.99 | 1.3206% |
| simt_coalesced | 61.0483–61.0755 | 61.0522–61.0909 | 9.00 | 1.3206% |
| smem_tiling | 22.4781–22.4997 | 22.4833–22.5084 | 24.44 | 1.3206% |
| vectorized_copy | 19.7620–19.7762 | 19.7633–19.8098 | 27.81 | 1.3206% |
| mma | 8.9865–9.0065 | 8.9837–9.0219 | 61.11 | 0.3318% |
| ldmatrix | 8.9009–8.9083 | 8.8970–8.9108 | 61.72 | 0.3318% |
| smem_padding | 7.1589–7.1649 | 7.1533–7.1696 | 76.75 | 0.3318% |
| smem_swizzle | 6.9646–6.9741 | 6.9593–6.9736 | 78.96 | 0.3318% |
| cp_async | 6.3461–6.3556 | 6.3437–6.3600 | 86.50 | 0.3318% |
| cp_async_cg | 6.4000–6.4101 | 6.3979–6.4171 | 85.79 | 0.3318% |
| l2_prefetch | 6.3993–6.4114 | 6.3996–6.4164 | 85.74 | 0.3318% |
| smem_double_buffer | 6.6759–6.6858 | 6.6759–6.6883 | 82.25 | 0.3318% |
| multistage_pipeline | 6.5055–6.5143 | 6.5072–6.5164 | 84.41 | 0.3318% |
| single_register_buffer | 6.6516–6.6589 | 6.6514–6.6627 | 82.58 | 0.3318% |
| register_double_buffer | 6.2071–6.2112 | 6.2075–6.2297 | 88.50 | 0.3318% |
| warp_swizzle | 6.1901–6.1933 | 6.1904–6.1954 | 88.76 | 0.3318% |
| block_swizzle | 6.2031–6.2058 | 6.2031–6.2095 | 88.57 | 0.3318% |
| collective_store | 6.1879–6.1921 | 6.1890–6.1965 | 88.76 | 0.3318% |
| register_reuse | 6.1877–6.1929 | 6.1879–6.1956 | 88.82 | 0.3318% |
| split_commit | 6.4298–6.4491 | 6.4298–6.4484 | 85.32 | 0.3318% |
| double_buffer_ca | 6.5152–6.5266 | 6.5156–6.5281 | 84.27 | 0.3318% |
| multistage_ca | 6.3792–6.3897 | 6.3795–6.3933 | 86.05 | 0.3318% |
| warp_collective_store | 6.1878–6.2042 | 6.1907–6.2062 | 88.62 | 0.3318% |
| warp_no_prefetch_hint | 6.1897–6.1933 | 6.1907–6.2122 | 88.74 | 0.3318% |
| warp_async_ca | 6.2079–6.2147 | 6.2095–6.2176 | 88.46 | 0.3318% |
| leetcuda_hgemm | 6.1876–6.1927 | 6.1882–6.1967 | 88.76 | 0.3318% |

</details>
