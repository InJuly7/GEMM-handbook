# h_histwrite_forced · 按标量清零四个桶并限制合并

[路线](route.md) · [本版源码](../controls/h_histwrite_forced.cu#L807) · 直接父版 [h_histwrite](h_histwrite.md) · [I957](https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh#L957) · [方法](../methods.md)

## 本版证据 · 实验

只给对应 LDS 访问加 volatile。检查宽指令是否减少，注意它同时约束调度。

**选择阶段**　从 4863.44 到 4863.28 μs。相关函数的设备汇编文本有差异，静态差异本身不能证明加速。

[h_histwrite](h_histwrite.md) → [h_histwrite_forced](h_histwrite_forced.md) 在 lds/C 从 23645.74 到 23644.09 μs，平均节时 +0.016%，落在 ±0.5% 内，未通过两序稳定性检查。正序 / 逆序节时 +0.030% / +0.001%，A/A 噪声 0.032%。两序原样本（本地） · 判定记录（本地）

S3 · BW1102 gfx938 · 72 CU。lds/C 为 856 行，FP32 步长 131076，窗口 131072−行号，起点 3。850 行触发修复，Top2048 输出 int32。CPU 按分数、低索引处理同分，再按索引升序，还原偏移。1,753,088 项零差异，两端哨兵及队列通过。另测 B 的短行、特殊值与跨窗边界。

| 版本 | 清计数 + 选择 + 修复 μs | P10–P90 μs | 千行/s | 选择 μs | 修复 μs |
|---|---:|---:|---:|---:|---:|
| [h_histwrite](h_histwrite.md) | 23645.74 | 23633.88–23658.11 | 36.20 | 4863.44 | 18788.06 |
| [h_histwrite_forced](h_histwrite_forced.md) | 23644.09 | 23637.40–23653.10 | 36.20 | 4863.28 | 18786.71 |

## HCU 指标

每格依次为**选择 / 修复**。动态计数按单次 launch，分段事件另测。外存按 DTK 请求宽度模型估算。汇编列为全函数静态指令条数，包含未走的分支。

| 指标 | [h_histwrite](h_histwrite.md) | [h_histwrite_forced](h_histwrite_forced.md) |
|---|---:|---:|
| CTA 数 | 856 / 72 | 856 / 72 |
| VGPR / 线程 | 50 / 43 | 50 / 43 |
| LDS B / CTA | 27392 / 132 | 27392 / 132 |
| 私有 B / 线程 | 0 / 0 | 0 / 0 |
| 驻留上限 CTA/CU | 2 / 2 | 2 / 2 |
| VALU | 60,472,290 / 1,038,842,978 | 60,650,338 / 1,038,842,978 |
| VMEM 读 | 875,764 / 57,395,854 | 875,764 / 57,395,854 |
| VMEM 写 | 1,964 / 109,650 | 56,748 / 109,650 |
| LDS 指令 | 3,754,445 / 54,414,552 | 3,795,533 / 54,414,552 |
| LDS 冲突 | 215,926,131 / 0 | 216,254,834 / 0 |
| LDS 等待事件 | 1,636,036,921 / 66,575,682 | 1,388,346,848 / 66,560,871 |
| L2 命中 % | 0.30 / 3.66 | 0.30 / 3.72 |
| 外部读 MiB | 857.27 / 14071.69 | 857.36 / 14076.08 |
| 外部写 MiB | 0.07 / 6.67 | 0.07 / 6.67 |
| 静态 global_load_dwordx4 | 10 / 0 | 10 / 0 |
| 静态 ds_read_b128 | 3 / 0 | 3 / 0 |
| 静态 ds_write_b128 | 30 / 0 | 29 / 0 |
| 静态 s_barrier | 107 / 8 | 107 / 8 |
| 静态 s_waitcnt | 814 / 64 | 818 / 64 |

每块 1024 线程，逻辑 warp32，物理 wave64。队列容量 72。DTK 26.04.1，hipcc -O3，正逆序各 13 组，每组 3 次。无逐 PC 等待样本，计数变化仅支持机制分析。构建与产物（本地） · 汇编（本地） · 正序（本地） · 逆序（本地） · hipprof（本地） · 指标表（本地） · [关联课程 vectorized-load-store](../../../third-party/kernel-opt-handbook/kernels/memory/vectorized_load_store.cu)
