# 从 register_reuse 到 Humming · H20-3e

> 历史实验。部分版本合并了多项变化。请从 [FP16 单项实验与测试报告](../../../../README.md) 查看直接父版、未提速版本及原版覆盖。

**[独立 CUDA 拆解与演进表](../standalone/README.md)**　从 [MMA](../../../src/legacy/standalone/mma.cu) 读到 [WGMMA](../../../src/legacy/standalone/wgmma.cu)、[Stream-K](../../../src/legacy/standalone/stream_k.cu) 和 [M 分组](../../../src/legacy/standalone/group_m.cu)。四个文件分别可用 nvcc 独立编译，随机输入 6.19525 → 3.92246 ms。另有三个还原原版的对照。下文记录早期依赖 Humming 的配置实验。

[后续 KDA 实验](shape.md) 从 `square_stream` 出发。预排 B 时，M 向分组与延后等待一起启用，实测 3.9107 ms，配对降幅约 0.25%。每次重排 B 时，直接写入目标布局让重排加 GEMM 耗时下降 10.84%。

**主要收益来自 WGMMA。** 在 64×256×32 分块、相同线程分工下，切换计算路径使整核耗时下降 **32.13%**。在接近终点的配置上，启用 Stream-K 又单独测得 **4.53%** 的降幅。两项对照的父版本不同，降幅不能相加。

| 4096 × 8192 × 8192，FP16 | 整数 ms | 均匀随机 ms | 随机 TFLOP/s | 相对起点 |
|---|---:|---:|---:|---:|
| [起点 register_reuse](../../../src/legacy/shared/experiments/register_reuse.hpp) | 6.1889 | 6.1887 | 88.83 | 1.00× |
| [终点 Humming，权重已准备](../../../../../../codex-output/humming-steps/src/humming/kernel.cu#L213) | 3.9280 | 3.9434 | 139.41 | **1.57×** |
| Humming，每次从行主序 B 重新排布 | 4.6943 | 4.6897 | 117.23 | **1.32×** |

[全部 23 个版本及测试结果](results.md) · [逐步配置](../../../../tools/legacy/SM90/variants.py) · [实际 CUDA 特化源码与反汇编](../../../../../../codex-output/humming-steps/src/) · [上次 Humming 实验](fp16.md)

## 建议阅读顺序

1. [起点和布局](../../../src/legacy/dispatch/bridge.cu) 从上轮随机输入中位数最低的 `register_reuse` 出发。先分别取消 CTA 分条和 warp 蛇形遍历，再用 [flat_weight.hpp](../../../src/legacy/dispatch/flat_weight.hpp#L39) 统一 B 的布局与矩阵片段加载，改成 156 个常驻 CTA，最后单独比较 L2 预取提示。起点和 LeetCUDA 原版在上次测试中的机器码一致。
2. [计算路径](../../../../tools/legacy/SM90/variants.py#L34) 在 Humming 内固定 CTA 和 warp 形状，比较 MMA 与 WGMMA。简洁的通过链是 [humming_mma](../../../../../../codex-output/humming-steps/src/humming_mma/kernel.cu) → [square_wgmma](../../../../../../codex-output/humming-steps/src/square_wgmma/kernel.cu) → [square_stream](../../../../../../codex-output/humming-steps/src/square_stream/kernel.cu)，耗时 5.9153 → 4.0436 → 3.9192 ms。
3. [恢复终点](../../../../tools/legacy/SM90/variants.py#L38) 在目标宽分块上依次启用 A、B、通道缩放的 TMA 加载，TMA 写回，warp 专职分工，M 方向分组，最后启用 Stream-K。部分相邻步骤有回退，详见[判定记录](../../../../../../codex-output/humming-steps/edges/)。

**归因边界**　从 `prefetch_256` 到 `humming_mma`（6.0597 → 5.9153 ms）切换了内核框架，包括共享内存排布、循环和写回、单位缩放以及编译器。该行只作对照。所有单项结论均在各自框架内比较。终点按实际 dispatch 选取，完整路线包含实验分支。

## Kernel 实验 · 两个决定性变化

| 相邻对照 | 计时中位数与范围，ms | NCU 证据 | 约束与代价 |
|---|---|---|---|
| [wide_warp → wgmma](../../../../../../codex-output/humming-steps/edges/wide_warp-wgmma.txt) | 5.9789（5.9764–6.0265）→ 4.0578（4.0271–4.0598），1.473× | 每线程寄存器 244 → 210。SASS 从 HMMA.16816.F16 切换为 HGMMA.64x64x16.F16 | 同为 128 线程、156 CTA。WGMMA 同时使用共享内存描述符与 warpgroup 协议，无法把收益缩减为单条指令的差值 |
| [grouped_raster → humming](../../../../../../codex-output/humming-steps/edges/grouped_raster-humming.txt) | 4.1303（4.1035–4.1332）→ 3.9434（3.9140–3.9464），1.047× | 各 SM 活跃周期极差除以最大值从 5.88% 降到 0.57%，与尾部负载更均匀一致 | warp 指令量从 2.25 亿增到 2.90 亿。跨 CTA 归约改变了 FP16 舍入顺序 |

[调度器](../../../../../../third-party/humming/humming/include/humming/scheduler.cuh#L110) 将 2,048 个输出 tile 分给 156 个 CTA，13 轮后余 20 个 tile。尾部有 20 × 256 个 K 分块，Stream-K 按每 CTA 最多 33 个分块切分。该策略依赖具体配置，例如在 [stream_first](../../../../../../codex-output/humming-steps/edges/wgmma-stream_first.txt) 上提前启用，未通过两组输入的加速判定。

对照 [wgmma](../../../../../../codex-output/humming-steps/kda/stall_hotspots_wgmma.txt) 和 [终点](../../../../../../codex-output/humming-steps/kda/stall_hotspots_humming.txt)，热点从 CTA 同步转向 mbarrier 和 warpgroup 等待。生产者和消费者混合采样，等待样本占比不能直接视为可消除的时间。

## 额外复测

把三个版本的全部 6 种顺序分别放进新进程。下表为各轮中位数再取中位数，独立于上面的三轮测试。[复测原始记录](../../../../../../codex-output/humming-steps/recheck/) · [校验汇总](../../../../../../codex-output/humming-steps/checks.txt)

| 配置 | 整数 ms | 随机 ms | 随机各轮范围 ms |
|---|---:|---:|---:|
| Humming 默认 | 3.9352 | 3.9467 | 3.9426–3.9562 |
| [square_stream](../../../../../../codex-output/humming-steps/src/square_stream/config.json) | 3.9034 | 3.9191 | 3.9183–3.9332 |
| [thin_stream](../../../../../../codex-output/humming-steps/src/thin_stream/config.json) | 3.9034 | 3.9196 | 3.9131–3.9262 |

两个分支均使用 WGMMA + Stream-K、普通异步拷贝和统一的计算线程，省去 TMA 与专职加载组。两组输入下均为 6/6 轮快于默认配置，随机输入约省 0.7%。两者间胜负随顺序变化。由于多个配置同时不同，这项比较不单独归因于 TMA。

**A 路径已复测**　在 `square_stream` 上只给 A 开启 TMA，随机输入 12 轮全部变慢，配对耗时中位数增加 1.54%。[实验与指标](shape.md)同时记录了等待时机、K 分块和 CTA 调度对照。

<details>
<summary>来源、数据与采集条件</summary>

- Humming [2c3631b](../../../../../../third-party/humming/humming/kernel/humming.py#L464) 上游限制权重位宽。复用用户的实验方法，仅在临时副本放行 FP16 × FP16 并为 JIT 加行号，[补丁](../../../../../../codex-output/humming-steps/experiment.diff)未更改上游 CUDA 算法。无量化，通道缩放为 1。输入、累加、输出均为 FP16。
- [运行时选择](../../../../../../third-party/humming/humming/kernel/humming.py#L717) 的 M 区间为 [392, 1073741824)，CTA 64×256×32，warp 64×64×32，3 stages，78 SM × 2 CTA，raster_group_m=36。终点通过默认分发执行，并核对显式配置的 kernel ID。[生产者与消费者](../../../../../../third-party/humming/humming/include/humming/kernel/humming_ws.cuh#L78) 各 128 线程。见 [TMA](../../../../../../third-party/humming/humming/include/humming/memory/g2s_pipeline.cuh#L175)、[WGMMA](../../../../../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L129) 和 [写回](../../../../../../third-party/humming/humming/include/humming/epilogue/pipeline.cuh#L81)。
- A[M,K]、B[K,N]、C[M,N] 行主序。Humming [权重转换](../../../../../../third-party/humming/humming/transform.py#L463) 后按 [K/8,N,8] 存放。单独测得两次数据重排约 0.762 ms。含重排一行直接计时两次拷贝加前向，使用预分配缓冲区，排除 JIT、分配和建层。每次都校验实际使用的 B 与原矩阵逐元素相等。
- 复用 [输入生成](../../../../benchmark.hpp#L111) 与 [cuBLAS FP32 参考](../../../src/legacy/shared/cublas.cu)。种子 0x12345678 和 0x9abcdef0，小整数 ±1/±2 完全一致。均匀随机 [-0.5,0.5) 相对 L2 阈值 2%，起点 0.3318%，终点 0.3304%。每次预填 NaN，全量检查 33,554,432 个输出。
- [环境](../../../../../../codex-output/humming-steps/env.txt) 为 NVIDIA H20-3e，驱动 580.105.08，CUDA 12.8.93，PyTorch 2.8.0，sm_90a。桥接版本使用 NVCC -O3，Humming 使用 NVRTC 和 ptxas -O3，均带行号。三轮独立进程按正序、逆序、正序运行，5 次预热后取 7 批 × 3 次的 CUDA Event 均值，共 21 个批均值取中位数。未锁频，[100 ms 采样](../../../../../../codex-output/humming-steps/gpu.csv)记录运行期间 SM 1980 MHz、显存 3201 MHz。
- [9 份 NCU 原始报告](../../../../../../codex-output/humming-steps/ncu/) 单独使用均匀随机输入，预热后仅在一次目标调用前后打开 profiler。NCU 2025.1.1，full、39 passes、kernel replay、cache all、clock base，平均 SM 频率约 1.64–1.65 GHz。按 [KDA 对比表](../../../../../../codex-output/humming-steps/kda/compare_register_reuse_vs_humming_mma_vs_wide_warp_vs_wgmma_vs_grouped_raster_vs_humming_vs_square_wgmma_vs_square_stream_vs_thin_stream.txt) 分析，未用 replay 耗时计算加速。各版 [118/123 项有效](../../../../../../codex-output/humming-steps/kda/coverage.json)，已补采 FMA 指标，剩余五项不在[本机查询清单](../../../../../../codex-output/humming-steps/metrics.gz)中，记 N/A。另有 6 项 CTC 计数不可读。

</details>

<details>
<summary>如何复现</summary>

在空闲 H20-3e 的新工作目录中放入 `gemm/fp16/experiments/src/legacy/` 下的 `shared/` 和 `dispatch/`. 另将 [benchmark.hpp](../../../../benchmark.hpp) 复制为工作目录下的 `shared/benchmark.hpp`, 构建脚本用 `-DFP16_SCRATCH` 选择此副本. 将 `gemm/fp16/tools/legacy/` 复制为工作目录中的 `tools/`，并保留仓库的 `third-party/humming/` 相对路径。使用 CUDA 12.8、PyTorch 2.8.0+cu128、cuda-bindings 12.9.11 和 cuda-pathfinder 1.10.2。脚本只修改工作目录下的临时副本。将下列输出目录带回项目根目录后再做离线分析。

```bash
export OUT=codex-output/humming-rerun
bash tools/SM90/run.sh
bash tools/SM90/recheck.sh
names=(register_reuse humming_mma wide_warp wgmma grouped_raster humming square_wgmma square_stream thin_stream)
bash tools/SM90/run.sh profile "${names[@]}"
```

在项目根目录中设置同一 OUT 和 names，配置好 Nsight Compute 的 extras/python 后执行以下命令。验证器会按复测数据更新本目录的 results.md。

```bash
args=()
for n in "${names[@]}"; do
    args+=(--report "$OUT/ncu/$n.ncu-rep" --tag "$n")
done
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --out "$OUT/kda" --hotspots
python3 -B gemm/fp16/tools/legacy/SM90/verify.py "$OUT"
```

本次使用的[源码快照](../../../../../../codex-output/humming-steps/pilot/measured-sources.tar.gz)和[构建哈希](../../../../../../codex-output/humming-steps/hashes.txt)保留了初测脚本。独立复测脚本见 [recheck.sh](../../../../tools/legacy/SM90/recheck.sh)，上游工作树未修改。

</details>
