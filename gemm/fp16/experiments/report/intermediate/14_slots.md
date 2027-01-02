# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / 14_slots / 双槽容量对照

**6549.6 us / 耗时为基线的 103.14% / 加速 0.970x** 共享内存翻倍, 仍逐块等待. 本步回退, 用于隔离双槽的容量代价.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](../../../mainline/report/dual_async.md) / [本版源码](../../src/intermediate/14_slots.cu) / [原始顺序](README.md)

**归档原因** 与保留基线 [dual_async](../../../mainline/report/dual_async.md) 历史同批节时 -3.136%, 新输入[独立复测](../mainline/validation.md)节时 -3.23824%, 复测未过线. 本页开头和差分保留原始直接基线 `dual_async`, 下方候选只复原当时的实验.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../../src/intermediate/14_slots.cu#L29)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. 第 i 块使用槽 i % 2. 等待并同步后才读取片段计算, 全部读完后再搬下一块.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 80 |
| CTA Tile | 128x128x32 | SMEM/CTA | 33 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 36.146% |
| Pipeline Stages | 2 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6347.3 | 6549.6 | - | - |
| 有效计算吞吐 (TFLOP/s) | 86.61 | 83.94 | 105.43 | 79.61% |
| DRAM 读写带宽 (GB/s) | 534.67 | 524.95 | 4814.30 | 10.90% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/14_slots.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.70 倍, 带宽仅占峰值 10.90%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/14_slots.cu#L84)相对基线 [dual_async](../../../mainline/dual_async.cu) 的差分节选.

```diff
@@ -35 +35 @@
-    constexpr int STAGES = 1;
+    constexpr int STAGES = 2;
@@ -84 +84 @@
-        load_tile(k, 0);
+        load_tile(k, (k / 32) % 2);
@@ -86 +86 @@
-        compute_tile(0);
+        compute_tile((k / 32) % 2);
@@ -100 +100 @@
-constexpr int Stages = 1, BM = 128, BN = 128, TileK = 32;
+constexpr int Stages = 2, BM = 128, BN = 128, TileK = 32;
@@ -104 +104 @@
-#include "../benchmark.hpp"
+#include "../../../benchmark.hpp"
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 | 同时保留两个 K32 分块 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.21% | 36.146% | 实测驻留率变化很小 |
| Long Scoreboard(长依赖等待) | 17.524% | 19.188% | 未提前搬运, 长依赖没有下降 |

节时 -3.136%. 此步不能单独通过准入. 保留它可分开测量缓冲空间和流水重叠的代价.

**计时批次** 耗时列用各版归档的两序合并中位数. 13 版耗时列来自 cleanL, 本页所有配对均来自 finalL (extra), 使用同批 13 版复测数据. G 和加速比只用同批配对, 不从耗时列反推.

## 2. 贪心优化

**当前瓶颈** 长依赖占 19.188%. 虽有两个槽, 每次提交后仍立即等到该块全部就绪, 留出了重叠空间.

该批次只有 1 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 提前搬运下一块

**观察** 共享空间已达到 33 KiB/CTA, 长依赖占 19.188%, 明显高于短依赖的 5.775%.

**分析** 另一槽空闲时可以先写入下一块, 当前块的计算与异步搬运执行在不同路径上.

**策略** 在[本版计算循环](../../src/intermediate/14_slots.cu#L84)先提交下一槽, 再算当前槽. 换槽前 wait_group 0 并同步, 循环后排空. 代价是额外调度和同步等待.

基线 `14_slots` / A `15_pingpong`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Long Scoreboard(长依赖等待) | 19.188% | 0.952% |
| Short Scoreboard(短依赖等待) | 5.775% | 12.283% |
| Barrier(屏障等待) | 5.849% | 18.925% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 88.632% | 87.994% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | 14_slots | 6549.6 | 1.000x | - | 本版 |
| A | [15_pingpong](../../src/intermediate/15_pingpong.cu) | 6520.1 | 1.004x | +0.430% | 复测未过线 |

**选择** A 显著降低长依赖占比, 但短依赖和屏障占比上升, 净收益低于 1%. 单项都未过线, 继续核对组合.

## 3. 协同优化

另记 B 为提前取 A 首片, C 为提前取 B 首片. 固定双槽, 直接用本版与各组合在 finalL 的原始日志重算. [关闭重叠的消融](../controls/q06_no_overlap.md)以 16 版为直接基线.

### A+B. 重叠搬运与 A 首片先读

**观察** 本版长依赖占 19.188%. 只重叠搬运时短依赖占比增高, 未达门槛.

**分析** 提前装入首片可以拉开 A 读取和使用的距离. 关闭提前搬运的 q06 也有损失, 表明需要配合.

**策略** 在[本版循环](../../src/intermediate/14_slots.cu#L86)换槽同步后先取 A 首片, 接着发下一块搬运再计算. 观察寄存器压力和驻留率.

基线 `14_slots` / A+B `next_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 5.775% | 3.685% |
| Barrier(屏障等待) | 5.849% | 23.339% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 88.632% | 95.416% |
| Registers per Thread(寄存器/线程) | 80 | 82 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 33 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.146% | 24.629% |

### A+C. 重叠搬运与 B 首片先读

**观察** 本版短依赖占 5.775%, 屏障占 5.849%. 重叠后片段等待仍需处理.

**分析** 转置加载 B 也在计算的依赖路径上, 提早发射的代价与 A 不同.

**策略** 在[本版循环](../../src/intermediate/14_slots.cu#L86)在换槽后先装 B 首片, 再发起下一块搬运. 让 A 保持随用随取, 检查片段占用.

基线 `14_slots` / A+C `q12_only_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 5.775% | 10.615% |
| Barrier(屏障等待) | 5.849% | 14.136% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 88.632% | 92.006% |
| Registers per Thread(寄存器/线程) | 80 | 72 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 33 |

### A+B+C. 同时先读两路首片

**观察** 本版 HMMA 达到 88.632%, 仍有 5.775% 短依赖, 单独重叠没有明显提速.

**分析** 同时提前读取两路可扩大独立指令窗口, 也会增加同时存活的片段. 相比 A+B 没有额外收益.

**策略** 在[本版循环](../../src/intermediate/14_slots.cu#L86)换槽后提前读两路首片再发下一块. 编译产物另有 LTC128B 提示, 收益不能只归给 B 先读.

基线 `14_slots` / A+B+C `q09_next_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 5.775% | 0.997% |
| Barrier(屏障等待) | 5.849% | 9.347% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 88.632% | 95.387% |
| Registers per Thread(寄存器/线程) | 80 | 92 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 33 |

### 组合结果

| 组合 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| A+B | [next_a](../../../mainline/next_a.cu) | 6013.9 | 1.089x | +8.171% | 待独立复测 |
| A+C | [q12_only_b](../../src/controls/q12_only_b.cu) | 6242.8 | 1.049x | +4.664% | 待独立复测 |
| A+B+C | [q09_next_b](../../src/controls/q09_next_b.cu) | 6023.4 | 1.087x | +8.029% | 待独立复测 |

**选择** `next_a` 在所列组合中历史节时最多, 待独立复测.

## 4. NCU 详细指标

<details>
<summary>展开查看本版 14_slots 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 8.752136752136751 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 80 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 34816 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7003936.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1663153726.191995 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 11648622.256410256 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 11678117.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 11320639.55448718 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 11311575.141025642 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 11182133.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 11635257.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 88.63228962294713 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 43.44063387727412 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 43.44063387727412 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 44.73501950936096 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 37.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 36.1459756837114 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 23.133424437575297 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 23.828123372706596 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 22.861567268566297 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 5.7784832301796705 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.2955428878648559 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.30578007393830586 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5260578385453064 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.13141020524039485 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 13.141020524039485 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1487635.6923076923 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 464142336.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.3968694803994293 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.3275172491621703 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 6.485428363583194 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 11.472291032274008 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 11.140345973522283 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 2.878710375166742 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.24140463486494348 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 6.485428363583194 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.40058339785889 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 22.81830887092635 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 22.15807240573678 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 22.78559594066487 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 10.681902509298038 % |
| `dram__bytes_read.sum`(显存读取总量) | 3609475840.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 10.48648351390737 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 515349631978.36194 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67263744.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.19541899539066754 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 112796120.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2101992.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 1.2456413415762095 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 47.774056664035946 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0041116029024124146 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 80.69723029997051 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 67108864.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 11037.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268424419.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4191212.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 8.306361968947614 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 2.533482238621529 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.2491048113884484 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 2.536336704421012 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 25.81746921547048 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.15298623434773626 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.06354285159140247 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.2491296957976208 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.02739699550728259 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.04148167666908959 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.025533575541151713 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.001237261442029622 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 9.759859181907791e-07 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 430993 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 82700 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 24891 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 22659 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 25210 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 250090 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 1549 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 700 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 12186 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 397 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 336 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 10 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 9985 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 277 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../mainline/14_slots.md)
