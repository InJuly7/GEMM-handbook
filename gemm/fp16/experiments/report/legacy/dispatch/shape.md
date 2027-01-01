# H20-3e 上的 FP16 GEMM · 4096 × 8192 × 8192

**B 可复用时，预排一次，在 `square_stream` 上同时启用 M 向分组和延后等待。** 随机输入整核达到 **3.9107 ms，140.58 TFLOP/s**。B 每次都要重排时，更大的收益来自一次直接拷贝，重排加 GEMM 省 **10.84%**。两项实验分别计时，收益不能相加。

## 两个开关一起用，能否超过单项？

[交叉实验](../../../../tools/legacy/SM90/cross.sh)另起 8 个进程，复用主实验的计时和校验方法。[组合配置](../../../../../../codex-output/h20-shape/cross/src/both/config.json)只改 `raster_group_m=8` 与 `wgmma_split_issue_wait=True`。下表是这一组的独立结果。

| 配置 | 小整数 ms | 随机 ms | 随机配对降幅 |
|---|---:|---:|---:|
| 基线 | 3.9039 | 3.9196 | — |
| 仅 M 向分组 | 3.8989 | 3.9174 | 0.075% |
| 仅延后等待 | 3.9013 | 3.9172 | 0.069% |
| [两项同时启用](../../../../../../codex-output/h20-shape/cross/src/both/kernel.cu#L214) | **3.8959** | **3.9107** | **0.246%** |

组合在两组输入上均 8/8 轮快于基线和两个单项。随机输入相对基线的逐轮降幅为 0.137%–0.313%，同版重复计时最大偏差 0.038%。中位耗时之比为 1.0023×，约省 9 μs。[组合 KDA](../../../../../../codex-output/h20-shape/cross/kda/metrics_key_both.txt)显示 DRAM 读量 0.830 GB、FP16 HGMMA 吞吐 98.45%、寄存器 125 个/线程。结果支持在当前机器使用该组合，尚未验证其他 shape。

## B 每次重排时，减少一次拷贝

以下均以原 `square_stream` 为基线，使用两组共 12 个进程。两种重排均调用原基线，未计入两个开关的收益。

| 均匀随机输入 | GPU 启动顺序 | 中位数 ms | 12 个进程的范围 ms |
|---|---|---:|---:|
| 原两步重排 | 转置 → 分组 → GEMM | 4.6800 | 4.6513–4.6980 |
| 直接重排 | 分组 → GEMM | **4.1728** | 4.1445–4.1924 |
| 已预排 | GEMM | **3.9200** | 3.8898–3.9381 |

[直接重排](../../../../tools/legacy/SM90/shape.py#L78)把连续的 B[K,N] 视作 [K/8,8,N]，交换后两维，用一次 `w.copy_(b.view(K//8, 8, N).transpose(1, 2))` 写入预分配的目标。省去 128 MiB 中间矩阵。独立测得重排 **0.7619 → 0.2551 ms**，约 2.99×。重排加 GEMM 是直接计时的 1.122×，12/12 轮获胜。

[KDA 计数](../../../../../../codex-output/h20-shape/summary.json)显示，原两次拷贝的 L1TEX 全局读取每请求分别触及 32 和 4 个 sector，直接重排为 8 个。总读取 sector 从 7550 万降到 1678 万，写入每请求都约 2 个。原因包括减少一遍读写与避开跨行转置。此处统计 L1TEX 请求，不能按同一比例推算 DRAM 流量。

## 五个单项对照与 KDA 诊断

随机输入基线为 **140.24 TFLOP/s**。每行只与基线比较。耗时为全部进程中位数，降幅为逐进程配对降幅的中位数，正值表示更快。两种统计量的排序可能不同。

| 变更 | 小整数 ms | 随机 ms | 随机降幅 | 随机胜场 |
|---|---:|---:|---:|---:|
| `square_stream` 基线 | 3.9033 | 3.9200 | — | — |
| [M 向分组 1 → 8](../../../../../../third-party/humming/humming/include/humming/scheduler.cuh#L238) | 3.8997 | 3.9178 | +0.090% | 12/12 |
| [推迟 WGMMA 等待](../../../../../../third-party/humming/humming/include/humming/kernel/humming.cuh#L152) | 3.9011 | 3.9175 | +0.069% | 12/12 |
| CTA 改成 64×256×32 | 3.8990 | 3.9139 | +0.134% | 7/12 |
| CTA 与 warp 的 K 深度 32 → 64 | 3.9057 | 3.9237 | −0.099% | 0/12 |
| 仅 A 启用 TMA | 3.9644 | 3.9801 | −1.539% | 0/12 |
| 同一基线重复运行 | 3.9032 | 3.9196 | +0.009% | 9/12 |

随机输入同版复测的配对差值绝对值最大为 0.127%。分组和延后等待各约省 2–4 μs，方向一致，幅度接近单轮波动。宽分块的随机中位数最低，但两组各 6 轮的中位数从 3.9138 变为 3.9710 ms，复测慢于同期基线 3.9256 ms。保留所有轮次，包括首轮小整数基线的 4.5301 ms。

| [KDA 证据](../../../../../../codex-output/h20-shape/kda/compare_square_stream_and_10_more.txt) | 基线 → 变体 | 如何解读 |
|---|---|---|
| FP16 dense HGMMA 吞吐，占持续峰值 | 98.20% → 延后等待 98.29% | 通用 Tensor 活跃度 24.55% 的分母不同。按本次 replay 的时钟、相同运算量和持续峰值估算，即便达到 100%，整核可省约 1.8%。正常计时频率不同，不能直接套用该上限 |
| [基线](../../../../../../codex-output/h20-shape/kda/stall_hotspots_square_stream.txt)与[延后等待](../../../../../../codex-output/h20-shape/kda/stall_hotspots_split_wait.txt)的主要 DEPBAR 采样占比 | 43.9% → 43.9% | 等待位置改变，主要热点仍在。多个 warp 同时等计算完成，采样占比无法换算成可省时间 |
| M 向分组后的 L2 命中率和 DRAM 读量 | 69.44% → 86.54%，1.877 → 0.830 GB | 读取减少 55.8%，HGMMA 吞吐仅升至 98.28%。本例对进一步节省读取不敏感 |
| K 加深后的动态共享内存和 HGMMA 吞吐 | 49 → 97 KiB/CTA，98.20% → 97.76% | 同时改变流水每级的大小与 [WGMMA swizzle](../../../../../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L43) 宽度（64 → 128 B），未观察到加速 |
| A 改 TMA 后每线程寄存器和动态 warp 指令 | 124 → 104，3.14 亿 → 4.28 亿 | SASS 确认走 UTMALDG，仍增加同步与控制工作，HGMMA 降到 97.12%。未单独量出同步的耗时 |

## 剩余机会

| 适用条件与位置 | 预期收益与置信度 | 验证方法 |
|---|---|---|
| 上游能直接产生 B[K/8,N,8] | 相比一次重排，完整调用最多再省约 6.1%，中等置信度。按 0.253 / 4.173 估计，假设上游无额外开销。纯 GEMM 不变 | 同时计时上游与 GEMM，核对布局和数值，确认新增写入代价低于 0.253 ms |
| 固定 B，进一步改善合并读取 | 整核预期收益低，中等置信度。分组已削减超过一半的 DRAM 读取，耗时仅改善约 0.1% | 对照分组前后每请求 sector 数、HGMMA 吞吐和整核计时，确认是否还存在供数不足 |

## 复现

<details>
<summary>正确性、采集和运行命令 · 12 次启动各覆盖 KDA 118/123 项</summary>

- [基线](../../../../../../codex-output/h20-shape/src/square_stream/config.json)为上一轮的 `square_stream`。WGMMA、Stream-K、3 级流水、普通异步拷贝，CTA 128×128×32，warp 64×32×32，78 SM × 2 CTA，每 CTA 256 线程。沿用 Humming 2c3631b 的[实验副本](../../../../../../codex-output/humming-steps/experiment.diff)，仅放行 FP16 权重并启用行号。无量化，通道缩放为 1。未改 CUDA kernel。
- M、N、K 分别为 4096、8192、8192。A[M,K]、B[K,N]、C[M,N] 均从行主序出发，Humming 消费 B[K/8,N,8]。输入、累加与输出均为 FP16。[生成器](../../../src/legacy/shared/main.cu#L38)种子为 0x12345678、0x9abcdef0。逐元素核对实际权重，C 预填 NaN，再对照 [cuBLAS FP32](../../../src/legacy/shared/cublas.cu) 检查 33,554,432 个输出。
- [计时](../../../../tools/legacy/SM90/shape.py#L28)分两组，每组 6 个新进程，每进程交错运行各配置并轮换顺序。每配置预热 5 次，用 CUDA Event 测 7 批，每批连续执行 3 次取均值，先取进程内中位数，再取进程间中位数。使用预分配缓冲区，排除建层、JIT 和分配。动态 B 场景每次重排同一输入，未模拟上游生成 B 的时间或缓存状态。
- [环境](../../../../../../codex-output/h20-shape/env.txt)为驱动 580.105.08、CUDA 12.8.93、PyTorch 2.8.0+cu128，[NVRTC 与 ptxas](../../../../../../codex-output/h20-shape/src/square_stream/cmdline.json) 使用 sm_90a、-O3 和行号。正常计时未锁频，保留了[首轮](../../../../../../codex-output/h20-shape/gpu.csv)与[复测](../../../../../../codex-output/h20-shape/confirm/gpu.csv)的 100 ms 采样。
- [全部校验通过](../../../../../../codex-output/h20-shape/checks.txt)。小整数 ±1/±2 与参考完全一致，均匀随机 [-0.5,0.5) 最大相对 L2 为 0.3304%，阈值 2%，无非有限值。主实验两组中每个配置的 cubin 逐字节相同，交叉组复用的三个配置也与主实验相同。显存占用超过 1500 MiB 的采样均为 SM 1980 MHz、显存 3201 MHz。
- [8 份 NCU 报告](../../../../../../codex-output/h20-shape/ncu/)和[组合报告](../../../../../../codex-output/h20-shape/cross/both.ncu-rep)单独使用随机输入，预热 5 次后用 profiler API 包围一次调用。每条重排启动为 131072 × 128，GEMM 为 156 × 256。采集用 NCU 2025.1.1、full 加 FMA 指标、kernel replay、cache all、clock base，GEMM 约 1.63–1.65 GHz。重放耗时不参与加速比。预编译的 PyTorch 拷贝缺少行号，按 SASS 定位。
- 离线使用 NCU 2026.4 和 KDA 9d6c4c1。[覆盖审计](../../../../../../codex-output/h20-shape/kda/coverage.json)与[组合审计](../../../../../../codex-output/h20-shape/cross/kda/coverage.json)各次启动缺少相同 5 项，涉及 UTCHMMA、tensor memory、UTCMMA、ICC、GCC，均不在[目标机查询清单](../../../../../../codex-output/h20-shape/metrics.gz)，记为 N/A。另有 6 项 CTC 指标无法读取。

在[上轮临时目录](README.md)运行，`OUT` 指向已由 `tools/SM90/run.sh` 生成、含 `src/register_reuse/entry.so` 的目录。选择新的 `SHAPE_OUT`。离线分析需要将 Nsight Compute 的 `extras/python` 加入 `PYTHONPATH`。

```bash
export SHAPE_OUT=codex-output/h20-shape-rerun
bash tools/SM90/shape.sh
bash tools/SM90/shape.sh profile square_stream split_wait tma_a long_k raster8 thin_stream
SHAPE_OUT="$SHAPE_OUT/confirm" bash tools/SM90/shape.sh
bash tools/SM90/shape.sh profile two_full one_full
bash tools/SM90/cross.sh
```

把输出目录带回仓库，在根目录设置相同的 `SHAPE_OUT` 后运行离线分析。

```bash
python3 -B gemm/fp16/tools/legacy/SM90/shape_report.py "$SHAPE_OUT"
```

[实验配置](../../../../tools/legacy/SM90/shape.py) · [采集脚本](../../../../tools/legacy/SM90/shape.sh) · [校验与分析](../../../../tools/legacy/SM90/shape_report.py) · [原始数据](../../../../../../codex-output/h20-shape/) · [汇总 JSON](../../../../../../codex-output/h20-shape/summary.json)

</details>
