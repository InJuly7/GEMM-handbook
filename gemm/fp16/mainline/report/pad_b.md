# FP16 GEMM / 4096x8192x8192 均匀随机输入 / pad_b / B 共享行距填充

**6840.2 us / 耗时为基线的 81.06% / 加速 1.234x** B 相邻行错开 4 个 bank, 共享读冲突大幅减少. 每个 CTA 多用 512 B.

[场景路线](README.md) / [上一版](ldmatrix_a.md) / [下一版](async_a.md) / [本版源码](../pad_b.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `ldmatrix_a` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +19.03998%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../pad_b.cu#L19)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程各搬两份 A 和 B 的 16 B 向量. A 用矩阵加载, B 按新行距手动组装.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16.5 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 47.815% |
| Pipeline Stages | 1 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 8437.9 | 6840.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 65.15 | 80.37 | 105.43 | 76.23% |
| DRAM 读写带宽 (GB/s) | 387.80 | 488.23 | 4814.30 | 10.14% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/pad_b.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.41 倍, 带宽仅占峰值 10.14%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../pad_b.cu#L29)相对基线 [ldmatrix_a](../ldmatrix_a.cu) 的差分节选.

```diff
@@ -29 +29 @@
-    constexpr int LDB = 128;
+    constexpr int LDB = 136;
@@ -94 +94 @@
-constexpr int Smem = Stages * TileK * (BM + BN + 0) * sizeof(half);
+constexpr int Smem = Stages * TileK * (BM + BN + 8) * sizeof(half);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 536.911 | 134.25 | 同列跨行的起始 bank 错开 |
| Short Scoreboard(短依赖等待) | 22.370% | 9.908% | 共享数据相关的短依赖占比降低 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16 | 16.5 | 每行预留 8 个 half, 共 32 行 |

只改变共享内存中 B 的行距, 全局 B 仍连续. 读冲突减少约 75%, 写冲突略有增加, 最终节时 +18.939%.

## 2. 贪心优化

本轮有 4 个单项. 基线为 `pad_b`. 时间取 screen 两序合并中位数, 加速比按配对 G 换算. 下表的 NCU 数值均取[本轮补采](../../experiments/report/steps/README.md), PC 占比以全部 PC 样本为分母.

### A. 置换 A 的共享地址

**观察** 共享读冲突 134.251 百万次, 短依赖占 9.912%.

**分析** A 的共享行距可能造成 bank 竞争. 列置换可分散相邻行的起始 bank.

**策略** 在 A 写入与矩阵加载时使用相同的 XOR 映射, 保持 16 B 对齐, 检查地址计算和寄存器代价.

基线 `pad_b` / A `x`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 134.251 | 0.026 |
| Short Scoreboard(短依赖等待) | 9.912% | 9.432% |
| Registers per Thread(寄存器/线程) | 64 | 72 |
| Achieved Occupancy(实测活跃 warp 占比) | 47.825% | 36.327% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 83.993% | 80.666% |

### B. 只改变 A 的搬运

**观察** 普通共享写 16.777 百万条, 异步拷贝 0 百万条.

**分析** A 的连续 16 B 数据不需在寄存器内变换. 直接入共享内存可省去显式读写.

**策略** 仅为 A 发 cp.async.ca, B 仍同步加载, 在消费前提交并等待, 核对屏障代价.

基线 `pad_b` / B `async_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 16.777 | 8.389 |
| LDGSTS via L1(经 L1, 百万条) | 0 | 8.389 |
| Shared Stores(普通共享写, 百万条) | 16.777 | 8.389 |
| Barrier(屏障等待) | 14.942% | 15.218% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 83.993% | 86.377% |

### C. 只改变 B 的搬运

**观察** 普通全局读 16.777 百万条, 长依赖占 18.345%.

**分析** B 仍由寄存器转入共享内存. 让硬件直接拷贝可缩短依赖链.

**策略** 仅将 B 的两个 16 B 向量改为 cp.async.ca, 每 K32 提交并等待一组, 检查同步开销.

基线 `pad_b` / C `b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 16.777 | 8.389 |
| LDGSTS via L1(经 L1, 百万条) | 0 | 8.389 |
| Long Scoreboard(长依赖等待) | 18.345% | 19.021% |
| Barrier(屏障等待) | 14.942% | 10.580% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 83.993% | 80.664% |

### D. B 转置矩阵加载

**观察** 普通共享读 134.218 百万条, 每线程 64 个寄存器.

**分析** B 片段由多次标量读拼装. 一次转置矩阵加载可直接交付两个寄存器.

**策略** 将 B 片段改由 ldmatrix.trans 加载, 观察指令减少能否抵消驻留率损失.

基线 `pad_b` / D `10_ld_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 134.218 | 0 |
| Warp Instructions(动态 warp 指令, 百万条) | 484.917 | 295.207 |
| Registers per Thread(寄存器/线程) | 64 | 89 |
| Achieved Occupancy(实测活跃 warp 占比) | 47.825% | 24.635% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 83.993% | 81.018% |

### 单项结果

| 单项 | 实现 | 耗时 (us) | 相对本版加速比 | 节时 | 判定 |
|---|---|---:|---:|---:|---|
| A | [x](../../experiments/report/steps/x.patch) | 7078.9 | 0.958x | -4.353% | 有回退 |
| B | [async_a](../async_a.cu) | 6617.9 | 1.025x | +2.399% | 主测提速 |
| C | [b](../../experiments/report/steps/b.patch) | 7089.8 | 0.956x | -4.568% | 有回退 |
| D | [10_ld_b](../../experiments/src/intermediate/10_ld_b.cu) | 7104.6 | 0.954x | -4.789% | 有回退 |

**选择** 仅 `async_a` 通过主测和保护组.

**保留路线** 下一步为 [async_a](async_a.md), 以本版为基线节时 +2.39900%, 加速 1.025x. [新输入复测](../../experiments/report/mainline/async_a.md)节时 +2.36240%, 通过.

**初筛记录** [原三项组合](../../experiments/report/intermediate/12_async_b.md)独立复测仅节时 0.90692%, 未过线. [原配对](../../experiments/report/mainline/validation.md)保留供复核.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 pad_b 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 6.564102564102564 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 64 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17920 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7372288.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1663620411.3121727 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 12264688.794871794 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 12284983.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 11898408.73076923 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 11901995.576923076 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 11757584.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 12246213.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 84.1802086303368 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 67.98386427955462 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 67.98386427955462 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 70.05555774850104 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 47.81473154811558 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.60142819079397 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.496587742550027 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.227537195321982 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.650867101889485 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.30884085085926294 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.31951776796578557 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.522339951707409 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1306264061828367 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 13.06264061828367 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1554221.9487179487 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 484917248.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 0.5819562762290709 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.56474657787788 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.9281004756738405 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 22.20522780140764 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 21.5485714719014 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.828912217915019 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.003529681736036821 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.9281004756738405 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 0.5854859579651077 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 21.68636458621023 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 21.0450521575842 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 21.64105461126578 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.934610664163495 % |
| `dram__bytes_read.sum`(显存读取总量) | 3529036800.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 9.740546597195552 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 478689492325.85596 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 70310144.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.19406406696794132 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 110282400.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2197192.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 4.83965143193808 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 50.10705177475578 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.01309588551521301 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 80.60001859857363 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 16777216.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 4210688.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 32768.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 184549376.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 134217728.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 16777216.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 35154.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268400302.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4193870.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 10.552169376473389 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 5.8142508645277395 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.3924206233943854 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 8.845845354748853 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 24.758732841475975 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 3.6699442829976707 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.09939436226232061 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.3642285262219218 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.026263070509306197 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.014091921142720197 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.022943360372271113 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.02279653968993811 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 3.711915223947641e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 453151 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 83898 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 44897 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 19301 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 67632 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 190117 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 27346 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 836 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 10267 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 114 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 277 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 167 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 8074 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 222 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/pad_b.md)
