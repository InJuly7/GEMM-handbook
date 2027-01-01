# HGEMM 优化方向 · H20-3e

[逐版报告与 NCU 指标](../reports.md) · [单套寄存器](reports/single_register_buffer.md) · [双套寄存器及 7 个对照](reports/register_double_buffer.md)

### Kernel 实验 · 三级流水中的寄存器双缓冲

**先看 [单套寄存器](../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L151) 和 [双套寄存器](../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L182) 的区别。** 固定三级共享内存缓冲，交替使用两套矩阵片段后，整核耗时下降 6.69%，加速 1.072×。LeetCUDA 原版已包含这项优化。

H20-3e，行主序 NN，M/N/K = 4096/8192/8192，输入、累加、输出均为 FP16。对比 cuBLAS FP32 参考，整数完全一致，均匀随机输入相对 L2 均为 0.3318%。随机输入的 CUDA Event 中位数与范围分别为 **6.6569 ms（6.6514–6.6627）** 和 **6.2117 ms（6.2075–6.2297）**。[逐轮对照](../../../../../../codex-output/sm80-stages/edges/single_register_buffer-register_double_buffer.txt)

| 关键证据 | 单套 | 双套 | 如何解读 |
|---|---:|---:|---|
| 屏障等待占全部 PC 样本 | 15.4% | 2.0% | 等待减少，采样比例无法直接换算成时间收益 |
| Tensor 管线活跃度，按 elapsed 周期 | 21.53% | 23.08% | 与更多计算和加载重叠的假设一致 |
| 每线程寄存器 | 76 | 93 | 预取会延长片段的存活时间 |
| 活跃 warp 占上限，按 active 周期 | 36.37% | 24.51% | 驻留率降低，实测仍更快 |

### 下一步验证什么

[LeetCUDA 原版](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp) 为 6.1935 ms（6.1882–6.1967）。[热点](../../../../../../codex-output/sm80-stages/kda/stall_hotspots_leetcuda_hgemm.txt)集中在两段 HMMA，主要为数学管线繁忙导致的发射等待。主循环屏障占 7.3% 的 PC 样本。现有证据只支持优先验证一项假设。

| 顺位 | 位置与假设 | 预期整核降幅 | 置信度 | 如何验证 |
|---:|---|---|---|---|
| 1 | [片段加载](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L186) 与 [两段 MMA](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L207) 之间，调整独立加载的发射顺序，尝试减少 [下一次同步](../../../src/legacy/shared/pipeline/leetcuda_hgemm.hpp#L242) 前的空隙 | 低。相邻实验改变 warp 遍历顺序的降幅仅 0.29%。当前每线程已用 96 个寄存器，继续预取可能增加压力 | 低 | 固定 tile、三级缓冲和写回，单独变更加载时机。核对 SASS、寄存器与 spill、可发射 warp 和屏障热点，以两轮独立计时超过噪声为准 |

**暂缓继续调整 CTA 分条。** [分条前后](../../../../../../codex-output/sm80-stages/edges/warp_swizzle-block_swizzle.txt) DRAM 读取从 3.619 降至 1.295 GB，耗时却从 6.1938 增至 6.2072 ms。继续提高 L2 命中率的收益缺少计时支持。

<details>
<summary>复现与覆盖 · 26 个实现各 118/123 项</summary>

- [本次正常计时](../../../../../../codex-output/sm80-stages/evidence/timing.txt)使用 CUDA 12.8.93、驱动 580.105.08，`-O3 -lineinfo`。每轮预热 5 次，7 批，每批 3 次，共三轮。未锁频，按 100 ms 采样。[输入种子与误差判定](README.md) · [全量数据](results.md)
- 本次用 KDA 重新读取[已有 NCU 报告](../../../../../../codex-output/sm80/evidence/ncu/)。[原始采样](../../../../../../codex-output/sm80/sass.json)与[分组后](../../../../../../codex-output/sm80-stages/sass.json)各 kernel 的 SASS 哈希相符。热点行号对应[原始快照](../../../../../../codex-output/sm80/evidence/measured-sources.tar.gz)，正文链接指向当前头文件。
- NCU 2025.1.1，`--set full --cache-control all --clock-control base --replay-mode kernel -k regex:^hgemm_ -s 5 -c 1`，每份报告一个目标 launch，39 passes。每块 256 线程，寄存器对照组 grid 为 (64,32,1)，原版为 (16,32,4)。NCU replay 仅用于指标分析。
- [覆盖率](../../../../../../codex-output/sm80-stages/kda/coverage.json)中缺少的五项均未出现在[该机查询清单](../../../../../../codex-output/sm80/evidence/metrics.gz)，记为 N/A。已使用补采 FMA 指标的完整报告。[KDA 比较表](../../../../../../codex-output/sm80-stages/kda/compare_simt_half2_and_25_more.txt) · [单套热点](../../../../../../codex-output/sm80-stages/kda/stall_hotspots_single_register_buffer.txt) · [双套热点](../../../../../../codex-output/sm80-stages/kda/stall_hotspots_register_double_buffer.txt)

</details>

<details>
<summary>历史实验 · 合并访问、K 分块、MMA、swizzle 与异步拷贝</summary>

以下计时和 NCU 采样来自[拆分前的源码快照](../../../../../../codex-output/sm80/evidence/measured-sources.tar.gz)。文中链接已指向当前实现。查看[名称对照](../../../../../../codex-output/sm80/kernel-names.json)或[拆分后复测结果](results.md)。

**连续加速主线到 cp_async，随机输入由 61.1305 ms 降至 6.3562 ms。** register_reuse 完整复现原版，6.1945 ms，88.75 TFLOP/s。cp_async_cg 之后存在回退，不能把每一步都当作收益。

行主序 NN，M/N/K = 4096/8192/8192，输入、输出和累加均为 FP16。26 个程序分别对比 cuBLAS FP32 累加的 33,554,432 个结果。整数完全一致，随机相对 L2 为 SIMT 1.3206%、MMA 0.3318%，均低于 2%。下文计时取随机输入的 CUDA Event 中位数，波动为 21 个批均值的范围。[历史计时数据](../../../../../../codex-output/sm80/verification.json)

### Kernel 实验 · smem_swizzle → cp_async · 单级异步搬运

**每线程每轮仍搬 4×16 B，单独换成 cp.async.ca 就获得 1.0973×。** smem_swizzle 为 6.9706 ms（6.9605–6.9767），cp_async 为 6.3562 ms（6.3426–6.3624）。两者均只分配一个 stage，cp_async 立即等待本组。

| 关键证据 | smem_swizzle | cp_async | 解读 |
|---|---:|---:|---|
| 普通全局加载 / LDGSTS，百万条 warp 指令 | 16.78 / 0 | 0 / 16.78 | 搬运改为直达共享内存 |
| 寄存器数 / 线程 | 88 | 80 | 中间值减少 |
| 活跃 warp 占上限，按 active 周期 | 24.61% | 36.21% | 更多 warp 可驻留 |
| barrier 占全部 PC 样本 | 10.6% | 16.7% | 等待仍然可见，不能据此声称跨轮重叠 |

[热点](../../../../../../codex-output/sm80-headers/historical/stall_hotspots_cp_async.txt)集中在 [MMA](../../../src/legacy/shared/pipeline/cp_async.hpp#L59) 和下一轮的加载调用附近。把提交粒度从 K=32 拆成两次 K=16 后，[split_commit](../../../src/legacy/shared/experiments/split_commit.hpp#L33) 退至 6.4390 ms。

### Kernel 实验 · warp_swizzle → block_swizzle · Block swizzle

**CTA 分条显著减少 DRAM 读取，却使整核略慢。** warp_swizzle 为 6.1917 ms（6.1905–6.1963），block_swizzle 为 6.2092 ms（6.2032–6.2102），相邻 0.9972×。[两轮结果](../../../../../../codex-output/sm80-headers/historical/warp_swizzle-block_swizzle.txt)均未通过。

| 关键证据 | warp_swizzle | block_swizzle | 解读 |
|---|---:|---:|---|
| L2 sector 命中率 | 69.90% | 87.27% | 跨块复用改善 |
| DRAM 读取，十进制 GB | 3.619 | 1.295 | 读流量减少约 64% |
| Tensor 管线活跃周期占 elapsed | 23.13% | 23.08% | 计算供给未同步改善 |
| math_pipe_throttle 占全部 PC 样本 | 83.7% | 85.5% | 热点仍在两段 HMMA，采样占比不能换算为可节省时间 |

### 其他关键证据

- **访存与 K 分块**。simt_half2 → simt_coalesced 全局读 sectors/request 从 6.00 降至 5.67，写回有效字节从 8 提至 16 B/sector，提速仅约 0.11%。simt_coalesced → smem_tiling 普通全局加载由 16.11 亿降至 1.34 亿条，vectorized_copy 向量化后再降至 1,678 万条。vectorized_copy → mma 从 HFMA2 切到 HMMA，耗时降约 54.5%。
- **共享内存布局**。ldmatrix → smem_padding → smem_swizzle 的共享加载 bank 冲突计数从 6.04 亿降到 1.34 亿，再到 26,914。B padding 和 A XOR 分开测得 1.2431× 和 1.0278×。这里采用 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`，与理论 excessive wavefronts 分开解释。
- **寄存器双缓冲**。single_register_buffer → register_double_buffer 从 6.6595 降到 6.2127 ms。barrier 样本占比从 15.4% 降至 2.0%，寄存器从 76 增至 93 个，活跃 warp 占上限从 36.37% 降至 24.51%。[原版写回](../../../src/legacy/shared/experiments/register_reuse.hpp#L376)的 RA 复用已被编译器消化，collective_store 与 register_reuse 机器码相同。

**可优化方向** · 仅列待验证假设

| 顺位 | 方向与位置 | 预计整核收益及依据 | 置信度 | 如何验证 |
|---:|---|---|---|---|
| 1 | [register_reuse 两段 MMA](../../../src/legacy/shared/experiments/register_reuse.hpp#L203) 与 [wait 后的屏障](../../../src/legacy/shared/experiments/register_reuse.hpp#L238) | 低。两段 MMA 是主要采样点，屏障约占 7.3% 样本。register_double_buffer → warp_swizzle 调整遍历仅约 0.3%，更早预取还可能增加寄存器压力 | 低 | 固定 tile、stage 和写回，单独改变片段加载时机，复核屏障 PC、eligible warps、寄存器和两轮独立计时 |

register_reuse 的 [NCU 规则](../../../../../../codex-output/sm80-headers/historical/rules_register_reuse.txt)提示跨行写回仅用 16 B/sector，但同一写回策略在两条分支的得失很小。缺少独占耗时证据，无法据规则百分比给出整核降幅。

<details>
<summary>复现与覆盖 · 26 份正式报告均为 118/123</summary>

- NVIDIA H20-3e，驱动 580.105.08，CUDA 12.8.93，NCU 2025.1.1，离线读取使用 2026.4.0。正常计时不锁频，100 ms 采样中计算进程显存达到 700 MiB 时均为 SM 1980 MHz、显存 3201 MHz。NCU 单独使用 base 时钟策略，实测平均 SM 频率随报告约 1.66–1.83 GHz。未混用 replay 和正常计时。
- `--profile` 生成相同随机输入，种子 0x12345678 和 0x9abcdef0。用 `-k regex:^hgemm_ -s 5 -c 1` 取第六次匹配 launch。每版 1 个 action、39 passes，kernel replay，cache-control all，导入行号和源码。block=256，block_swizzle–register_reuse 和 leetcuda_hgemm 用 (16,32,4)，其余用 (64,32,1)。[环境](../../../../../../codex-output/sm80/evidence/env.txt) · [完整参数](../../../../tools/legacy/SM80/test.sh) · [指令及 launch 核查](../../../../../../codex-output/sm80/audit.txt)
- [首次 full](../../../../../../codex-output/sm80/pilot/coverage.json) 为 117/123。[查询清单](../../../../../../codex-output/sm80/evidence/metrics.gz)确认可补采 `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`。在 full 命令中追加该指标并重新采集，未拼接不同运行。其余五项在该 GPU 和工具版本的查询清单中均不可用，记 N/A，分别涉及 UTCHMMA、tensor memory、UTCMMA、ICC 和 GCC 指令缓存。精确名称见 [coverage.json](../../../../../../codex-output/sm80/kda/coverage.json)。日志另有 6 项 CTC 计数不可读，未用于结论。
- LeetCUDA 8cf84d6，kernel-opt-handbook 7278463，KDA 9d6c4c1。[全部原始报告](../../../../../../codex-output/sm80/evidence/ncu/) · [指标对照](../../../../../../codex-output/sm80/kda/compare_ca2_and_25_more.txt) · [register_reuse 热点](../../../../../../codex-output/sm80-headers/historical/stall_hotspots_register_reuse.txt) · [运行步骤](README.md)

</details>

</details>
