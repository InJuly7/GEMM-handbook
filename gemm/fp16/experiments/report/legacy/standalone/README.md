# 从 MMA 到 Humming · 独立 CUDA 实现

> 历史实验。部分版本合并了多项变化。请从 [FP16 单项实验与测试报告](../../../../README.md) 查看直接父版、未提速版本及原版覆盖。

**独立测试报告**　[MMA](mma.md) → [WGMMA](wgmma.md) → [Stream-K](stream_k.md) → [M 分组和三个对照](group_m.md)。各页使用补采的 39 passes 数据，原有 3 passes 结果保留在下文。[采样差异与复现](../reports.md#reproduce)

**主线只读 4 个文件**　[mma.cu](../../../src/legacy/standalone/mma.cu#L94) → [wgmma.cu](../../../src/legacy/standalone/wgmma.cu#L60) → [stream_k.cu](../../../src/legacy/standalone/stream_k.cu#L200) → [group_m.cu](../../../src/legacy/standalone/group_m.cu#L200)。每个文件都可单独复制、编译、运行，依赖 CUDA 12.8 和 cuBLAS。先读 `gemm` 的分工，再看 `accumulate` 的三级流水。文件后半段为独立测试。

H20-3e，M × N × K = 4096 × 8192 × 8192，FP16 输入、累加、输出。预排 B 时，主线从 **6.19525 降到 3.92246 ms**，加速 **1.579×**，达到 **140.16 TFLOP/s**。上轮 Humming 最快配置本次重测为 **3.90994 ms**，主线比它多用 0.32% 时间。

## 演进表

每行只和直接父版比较。倍速为父版耗时除以本版耗时，距原版按随机输入计算。所有行通过数值校验，点击判定可看每轮记录。

| 文件 | 直接父版 | 本步策略 | 整数 ms | 倍速 | 随机 ms | 倍速 | 距原版 | 稳定加速 |
|---|---|---|---:|---:|---:|---:|---:|---|
| [mma](../../../src/legacy/standalone/mma.cu#L49) | — | 预排权重的 MMA 起点 | 6.19611 | — | 6.19525 | — | +58.45% | 基线 |
| [wgmma](../../../src/legacy/standalone/wgmma.cu#L60) | mma | [tensor-core-dispatch](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/tensor_core_dispatch.cu) | 4.15698 | 1.49053× | 4.17550 | 1.48371× | +6.79% | [通过](../../../../../../codex-output/humming-cuda/final/edges/mma-wgmma.txt) |
| [stream_k](../../../src/legacy/standalone/stream_k.cu#L200) | wgmma | [work-partition](../../../../../../third-party/kernel-opt-handbook/kernels/parallel/work_partition.cu) | 3.91114 | 1.06286× | 3.93270 | 1.06174× | +0.58% | [通过](../../../../../../codex-output/humming-cuda/final/edges/wgmma-stream_k.txt) |
| [group_m](../../../src/legacy/standalone/group_m.cu#L200) | stream_k | [block-swizzle](../../../../../../third-party/kernel-opt-handbook/kernels/memory/block_swizzle.cu) | 3.90226 | 1.00228× | **3.92246** | 1.00261× | +0.32% | [通过](../../../../../../codex-output/humming-cuda/final/edges/stream_k-group_m.txt) |
| [split_wait](../../../src/legacy/standalone/split_wait.cu#L104) | group_m | [wgmma-async-overlap](../../../../../../third-party/kernel-opt-handbook/kernels/architecture/wgmma_async_overlap.cu) | 3.90197 | 1.00007× | 3.92290 | 0.99989× | +0.33% | [对照](../../../../../../codex-output/humming-cuda/final/edges/group_m-split_wait.txt) |
| [permute_b](../../../src/legacy/standalone/permute_b.cu#L33) | split_wait | [layout-transform](../../../../../../third-party/kernel-opt-handbook/kernels/memory/layout_transform.cu) | 3.90206 | 0.99998× | 3.92173 | 1.00030× | +0.30% | [对照](../../../../../../codex-output/humming-cuda/final/edges/split_wait-permute_b.txt) |
| [warpgroup_store](../../../src/legacy/standalone/warpgroup_store.cu#L140) | permute_b | [selective-synchronization](../../../../../../third-party/kernel-opt-handbook/kernels/pipeline/selective_synchronization.cu) | 3.90342 | 0.99965× | 3.92468 | 0.99925× | +0.38% | [对照](../../../../../../codex-output/humming-cuda/final/edges/permute_b-warpgroup_store.txt) |

**和上一章的衔接**　[LeetCUDA 末版 register_reuse](../../../src/legacy/shared/experiments/register_reuse.hpp) 本次重测为 6.19097 / 6.19302 ms（整数 / 随机）。保留 128×128×32 分块、64×32 的 warp 输出、双寄存器片段、三级异步拷贝和 FP16 MMA。进入 Humming 基线时一起对齐了 B 的物理布局、共享内存、常驻调度与带单位缩放的写回，这段只做衔接对照。Humming 框架内 [humming_mma](../../../../../../codex-output/humming-cuda/reference/src/humming_mma/config.json) 为 5.96261 / 5.96714 ms，独立 MMA 随机耗时高 3.82%。

## 为什么前三步有效

1. **[WGMMA](../../../../../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L129)**　原先每个 warp 用 `ldmatrix` 取 A、B 再计算。现在每 128 个线程通过共享内存描述符直接读取 A、B，算 64×128。每个 K=16 片段发两条 m64n64k16。片段归属和写回坐标随指令改变。SASS 从 HMMA.16816.F16 转为 HGMMA.64x64x16.F16，寄存器从 128 降到 96 个/线程。随机耗时下降 32.60%。
2. **[Stream-K](../../../../../../third-party/humming/humming/include/humming/scheduler.cuh#L110)**　156 个 CTA 做完 13 轮整块后，余下 20 个 tile。把这 20×256 个 K 分块连续切分，每 CTA 至多领 33 个。一个 tile 的最后一段 K 先写 C，其他段等它发布后用 [half2 原子加](../../../src/legacy/standalone/stream_k.cu#L168)。归约与分工同时引入，缺少归约会覆盖部分和。各 SM 活跃周期极差除以最大值从 7.35% 降到 0.62%，随机耗时下降 5.81%。
3. **[M 向分组](../../../../../../third-party/humming/humming/include/humming/scheduler.cuh#L238)**　每组 8 个 M 块先使用同一列块的 B。L2 命中率从 70.90% 升到 81.75%，DRAM 读取从 1.877 降到 0.830 GB。此时 FP16 HGMMA 吞吐已达持续峰值的 98.43%，随机耗时只下降 0.26%。[另一轮结果](../../../../../../codex-output/humming-cuda/measured/edges/stream_k-group_m.txt)也通过，但接近同版波动。

**还原原版时的三个对照**　[推迟第二组等待](../../../../../../third-party/humming/humming/include/humming/kernel/humming.cuh#L152)后随机输入胜负随顺序改变。[B 在共享内存中的列置换](../../../../../../third-party/humming/humming/include/humming/memory/g2s_loader/loader_b.cuh#L150)要求同步调整[写回逆映射](../../../src/legacy/standalone/permute_b.cu#L155)，小整数没有加速。[分组写回](../../../../../../third-party/humming/humming/include/humming/epilogue/gmem_writer.cuh#L121)让两个 warpgroup 各管 64 行，使用独立的命名屏障与归约计数器，换 tile 前仍要保护共享缓冲。两组输入均略慢。三个文件保留用于理解原版。

## 单版运行

从项目根目录执行以下命令。各版 main 中的 Lambda 用 `cudaLaunchCooperativeKernel` 显式协作启动. 保留相邻的 [cooperative.hpp](../../../src/legacy/cooperative.hpp), 无需 Python、Humming 或 CUTLASS. 可加 `--profile` 只执行随机输入的 6 次协作启动.

```bash
cd gemm/fp16/experiments/src/legacy/standalone
nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo group_m.cu -lcublas -o group_m
./group_m
```

<details>
<summary>复测、正确性和原版边界</summary>

- [目标特化](../../../../../../codex-output/humming-cuda/reference/src/both/kernel.cu#L211)来自 Humming 2c3631b 的 [FP16 实验副本](../../../../../../codex-output/humming-steps/experiment.diff)，选定 [both](../../../../../../codex-output/humming-cuda/reference/src/both/config.json)，双输入均为 FP16，无量化，单位通道缩放。由 [shape.py](../../../../tools/legacy/SM90/shape.py) 传入显式配置，复测 cubin 与[上轮](../../../../../../codex-output/h20-shape/cross/src/both/kernel.cubin)逐字节一致。该路径的 [SS 条件](../../../../../../third-party/humming/humming/include/humming/utils/context.cuh#L68)成立，使用普通 cp.async，无 TMA 和专职加载组。上游默认宽分块配置另见[上一轮](../dispatch/README.md)。
- 独立版限定此 shape 和对齐条件，不处理变长、量化、MoE 或其他分发。A[M,K]、原始 B[K,N]、C[M,N] 行主序。计时前按 [K/8,N,8] 重排 B。主线 48 KiB 共享内存，含写回复用，用协作启动保证 156 个 CTA 同时驻留。上游使用自己的启动器和 49 KiB 动态共享内存。独立版把单位缩放从全局内存直接读入寄存器，沿用 CUDA 原子和同步原语，保留最后一个 tile 结束时的流水排空。最后一版按上述结构还原，未逐指令复制。
- [测试环境](../../../../../../codex-output/humming-cuda/final/env.txt)为 H20-3e，78 SM，CUDA 12.8.93，驱动 580.105.08。[普通计时](../../../../../../codex-output/humming-cuda/final/gpu.csv)未锁频，GPU 利用率超过 75% 时采样为 1980 / 3201 MHz。每进程预热 5 次，7 批各跑 3 次，取 CUDA Event 批均值的中位数。表内对四个进程中位数再取中位数。前两轮正逆序配对，后两轮同版正逆序波动取父子较大值。两组输入在前两轮均超过波动才进入主线。Humming 原版用[原接口](../../../../tools/legacy/SM90/reference.sh)独立测三轮，整数 3.89711 ms、随机 3.90994 ms，差距仅供定位。
- 两个种子为 0x12345678 和 0x9abcdef0。C 预填 NaN，计时前后分别对照原始 B 的 cuBLAS FP32 参考，检查全部 33,554,432 个元素与归约计数器。小整数 ±1/±2 完全一致，均匀随机 [-0.5,0.5) 相对 L2 最大 0.3318%，阈值 2%。跨 CTA 原子加的舍入顺序可变。初版直接展开循环时，单个 K 分块的尾段曾产生[非有限值](../../../../../../codex-output/humming-cuda/pilot/check.res)，改为[整圈和尾段分开执行](../../../src/legacy/standalone/stream_k.cu#L121)后通过。
- [NCU 数据](../../../../../../codex-output/humming-cuda/ncu.json)只用于分析。按函数名 gemm 跳过 33 次，采集随机输入第一个计时批的第一次启动，3 passes、kernel replay、cache all、clock base。七版分别对首个目标启动做 Compute Sanitizer memcheck，均报 0 errors。[首批六版](../../../../../../codex-output/humming-cuda/measured/)与[完整复测](../../../../../../codex-output/humming-cuda/final/)的六个共有版本 SASS 一致。[采集命令](../../../../tools/legacy/SM90/standalone/profile.sh)可在独立计时后执行。

在项目根目录复测全套，需同时保留 SM80 参照、策略库和相邻检查脚本。单版运行无此要求。

```bash
export OUT=codex-output/humming-cuda/rerun
bash gemm/fp16/tools/legacy/SM90/standalone/test.sh
python3 -B gemm/fp16/tools/legacy/SM90/standalone/check.py
```

</details>
