# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / wgmma_persistent / 常驻网格

**4059.2 us / 耗时为基线的 97.25% / 加速 1.028x** 保持 WGMMA 和宽分块, 改为 156 个常驻 CTA.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](wgmma_wide.md) / [本版源码](../../src/intermediate/wgmma_persistent.cu) / [原始顺序](README.md)

[独立 CUDA 版](../standalone/README.md)重新编译并采样. 本步节时 +2.74693%. 新输入独立复测节时 +2.43520%, 通过. **归档原因** 预排分支超过本轮独立变量上限或未过线. 本页加速比仅对应页首配对基线. 现行路线与候选比较见 [next_a 重选](../reselection/README.md).

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | packed 物理布局 [1024, 8192, 8] 按 [K/8, N, 8] 连续 |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |
| `scale` | 辅助输入 | [8192] | FP16 | 实际读取每列系数, 均为 1 |
| `locks` | 工作区 | [65536] | int32 | 已分配, 未启用 Stream-K |

B 预排与工作区初始化在计时外, GEMM 内的写回计入耗时.

**[执行分工](../../src/intermediate/wgmma_persistent.cu#L77)** 156 个常驻 CTA 处理 2048 个输出块, 每个负责 13 或 14 块. 128 个线程搬运和计算. 每 K32 每线程搬 2 个 A 和 8 个 B 的 16 B 向量, 每线程累加 128 个 FP16 元素. 4 个 warp 组成一个 warpgroup, 用共享内存描述符共同发射. 每 K32 沿 N 切 4 段, 沿 K 做 2 步, 共 8 条 WGMMA.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 156x1x1 / 128x1x1 | 寄存器/线程 | 163 |
| CTA Tile | 64x256x32 | SMEM/CTA | 93 KiB, 另有驱动保留 1 KiB |
| [源码 Warp Tile](../../src/intermediate/wgmma_persistent.cu#L10) | 64x64x32 | 实测 Occupancy | 12.428% |
| [单条 WGMMA](../../src/intermediate/wgmma_persistent.cu#L31) | 64x64x16 | Warpgroup Tile | 64x256x32 |
| Pipeline Stages | 3 | 计算路径 | HGMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 4172.2 | 4059.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 131.77 | 135.43 | 158.15 | 85.64% |
| DRAM 读写带宽 (GB/s) | 436.71 | 448.98 | 4814.30 | 9.33% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/wgmma_persistent.md)估算, HGMMA FP16 每 SM 每周期 1024 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 仅估算矩阵主数据, 忽略 scale 和工作区流量. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 3476.2 us, 访存 55.8 us, 下界 3476.2 us. 实际 DRAM 读写为最低量的 7.37 倍, 带宽仅占峰值 9.33%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/wgmma_persistent.cu#L10)相对基线 [wgmma_wide](../../src/intermediate/wgmma_wide.cu) 的差分节选.

```diff
@@ -10 +10 @@
-constexpr int BM = 64, BN = 256, WN = 64, Grid = 2048;
+constexpr int BM = 64, BN = 256, WN = 64, Grid = 156;
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Achieved Occupancy(实测活跃 warp 占比) | 12.486% | 12.428% | 检查常驻资源代价 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 7.185% | 4.545% | 检查各 SM 的结束时间差异 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.903% | 94.951% | 整核矩阵管线利用率 |

只改网格节时 +2.747%. 每个 CTA 仍可能比其他 CTA 多处理一块.

## 2. 贪心优化

列出 2 个可由本轮直接配对的单项. 耗时与加速比口径同上.

### A. Stream-K 分摊尾波

**观察** SM 活跃周期极差为 4.545%, 全局原子与归约扇区为 0. HGMMA 已达持续峰值的 94.951%.

**分析** 13 轮整块任务后还有 20 块, 只有约八分之一的 CTA 继续算. 可以沿 K 拆分这些块, 让空闲 CTA 分担.

**策略** 对照[本版代码](../../src/intermediate/wgmma_persistent.cu#L82), 只对尾部切 K, 写出首段后用 half2 原子累加其他部分和, 完成后复位锁. 代价是归约流量和求和顺序变化.

基线 `wgmma_persistent` / A `stream_k`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 4.545% | 0.568% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 94.951% | 97.785% |
| Atomic and Reduction Sectors(全局原子及归约扇区) | 0 | 635035 |
| Registers per Thread(寄存器/线程) | 163 | 144 |

### B. 取消常驻网格

**观察** 每个 CTA 依次负责 13 或 14 个输出块, SM 活跃周期极差为 4.545%, 动态 warp 指令有 300.849 百万条.

**分析** 每个输出块独立领取可交给硬件分派, 但需要重复初始化, 最后一波仍然可能不满.

**策略** 对照[本版代码](../../src/intermediate/wgmma_persistent.cu#L10), 把网格改回 2048 个 CTA, 保持 WGMMA 路径不变. 比较尾部差异和发射开销.

基线 `wgmma_persistent` / B `c01_no_grid`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 4.545% | 7.179% |
| Warp Instructions(动态 warp 指令, 百万条) | 300.849 | 300.917 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 94.951% | 91.962% |
| Achieved Occupancy(实测活跃 warp 占比) | 12.428% | 12.486% |

### 实测结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |
|---|---|---:|---:|---:|---|
| A | [stream_k](../../src/intermediate/stream_k.cu) | 3969.3 | 1.022x | +2.182% | 独立复测通过 |
| B | [c01_no_grid](../../src/controls/c01_no_grid.cu) | 4172.4 | 0.972x | -2.844% | 有回退 |

**选择** Stream-K 通过两轮准入. [c02_no_wide](../controls/c02_no_wide.md) 同时改变 warp 分块与组内写回, 不计入单项.

**历史分支** [stream_k](stream_k.md) 对本版节时 +2.18195%, 加速 1.022x, 仅用于解释原分支.

[计时证据与代码指纹](../mainline/wgmma_persistent.md)

## 3. NCU 详细指标

<details>
<summary>展开查看本版 wgmma_persistent 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 156 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 128 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 156 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 128 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 163 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 96256 byte/block |
| `launch__thread_count`(启动线程总数) | 19968 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 16.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4407072.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1644844718.3445387 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7248949.102564103 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7268631.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6990724.08974359 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6990987.807692308 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6903992.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7232738.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 94.95114826812295 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 25.20742679535706 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 25.20742679535706 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 26.137558650166103 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.428241124361925 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.954074319591633 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.09999095373795 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.898607967709724 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 1.9880109889170554 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.14235851396406923 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.1472213731779177 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5517151148199226 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.13793426802112255 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 13.793426802112254 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 964258.4102564103 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 300848624.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 3.296422753976796 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 3.1791161664936647 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 8.304888515910527 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 5.642754908802009 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 5.441951683075971 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.824699036652956 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.661638284420644 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 8.304888515910527 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 4.2826829968779085 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.613690509812386 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.737787067030737 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.41004861482751 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.135928412728912 % |
| `dram__bytes_read.sum`(显存读取总量) | 1909026048.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 8.814384639504835 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 433173328686.25696 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 69640192.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3215437732240768 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 59657064.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2176256.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 69.14108326029778 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17498112.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 196608.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 335577088.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 335577088.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 20973568.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.2984761590628938 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.04514203738345392 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.4788357888798845 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 12.251620343089574 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.004657073299382154 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.015186635932691445 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.005497131905744368 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.03303887600210987 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.007039326220951697 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.21075272224047573 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0012280270017493945 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.027737809070408577 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 266281 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 5587 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 809 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 8792 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 226042 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 115 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 292 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 130 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 614 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 3844 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 51 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 490 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 18699 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 120 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
