# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / consumer_unroll / B 分组预排, 三级流水与消费展开

**5956.2 us / 耗时为基线的 84.04% / 加速 1.190x** B 每 8 个 K 相邻存放, 异步搬运用三级环形缓冲, 消费循环展开三次.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](mma_prepacked.md) / [本版源码](../../src/intermediate/consumer_unroll.cu) / [原始顺序](README.md)

[独立 CUDA 版](../standalone/README.md)重新编译并采样. 本步节时 +15.95891%. 新输入独立复测节时 +16.25206%, 通过. **归档原因** 预排分支超过本轮独立变量上限或未过线. 本页加速比仅对应页首配对基线. 现行路线与候选比较见 [next_a 重选](../reselection/README.md).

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

**[执行分工](../../src/intermediate/consumer_unroll.cu#L73)** 每个 CTA 负责一个输出块. 256 个线程搬运和计算, 每 K32 每线程各搬 2 个 A 和 B 的 16 B 向量. 8 个 warp 排成 2x4, 每 warp 计算 64x32, 每线程累加 64 个 FP16 元素. cp.async.cg 提交后等待所需的组并做 CTA 同步, 再以 ldmatrix.x4 和 x2 取 A 和 B 供 HMMA16816 使用.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 2048x1x1 / 256x1x1 | 寄存器/线程 | 126 |
| CTA Tile | 128x128x32 | SMEM/CTA | 81 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 24.532% |
| Pipeline Stages | 3 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 7081.6 | 5956.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 77.63 | 92.30 | 105.43 | 87.54% |
| DRAM 读写带宽 (GB/s) | 483.23 | 570.61 | 4814.30 | 11.85% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/consumer_unroll.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 仅估算矩阵主数据, 忽略 scale 和工作区流量. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.80 倍, 带宽仅占峰值 11.85%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/consumer_unroll.cu#L19)相对基线 [mma_prepacked](../../src/intermediate/mma_prepacked.cu) 的差分节选.

```diff
@@ -18,2 +18,2 @@
-constexpr int Stages = 2, Threads = 256, MathThreads = 256;
-constexpr int ConsumerUnroll = 1;
+constexpr int Stages = 3, Threads = 256, MathThreads = 256;
+constexpr int ConsumerUnroll = 3;
@@ -102 +102 @@
-                    const unsigned src = col * 1024 + k;
+                    const unsigned src = k * 8192 + col;
@@ -241 +243 @@
-    dst[n * K + k] = src[i];
+    dst[((k / 8) * N + n) * 8 + k % 8] = src[i];
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| HMMA FP16(稠密路径持续峰值, elapsed) | 82.598% | 96.26% | 检查整核计算利用率 |
| Global Load Sectors(全局读, 百万扇区) | 402.67 | 268.452 | 换布局后检查读扇区 |
| Registers per Thread(寄存器/线程) | 114 | 126 | 更多活跃值会占用寄存器 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 65 | 81 | 三级流水多占一个槽 |
| Warp Instructions(动态 warp 指令, 百万条) | 555.876 | 320.537 | 展开后减少动态索引 |

三项合计节时 +15.959%. 该值来自两端直接配对, 不能只归给展开.

## 2. 贪心优化

列出 1 个可由本轮直接配对的单项. 耗时与加速比口径同上.

### A. 改成 156 个常驻 CTA

**观察** 2048 个 CTA 分给 78 个 SM, SM 活跃周期极差为 3.733%, 动态 warp 指令有 320.537 百万条.

**分析** 固定网格使一个 CTA 能处理多个输出块, 有机会摊薄启动和初始化开销. 2048 除以 156 仍余 20 块.

**策略** 对照[本版代码](../../src/intermediate/consumer_unroll.cu#L17), 将 Grid 从 2048 改到 156, 复用现有调度循环. 检查资源驻留率和最后一轮的不均衡.

基线 `consumer_unroll` / A `21_persistent`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 320.537 | 320.34 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.733% | 3.808% |
| DRAM Read(显存读取量, GB) | 3.634 | 3.186 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.532% | 19.08% |

### 实测结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |
|---|---|---:|---:|---:|---|
| A | [21_persistent](../../src/intermediate/21_persistent.cu) | 5984.8 | 0.995x | -0.479% | 有回退 |

**选择** 单独常驻使耗时增加, 转看已有的同批组合.

## 3. 协同优化

A 常驻, B 宽 CTA, C 宽 warp, D WGMMA SS. 每组直接对本版计时, 不相加单项节时.

### A+B. 常驻 + 宽 CTA

**观察** SM 活跃周期极差 3.733%, L2 命中率 44.921%.

**分析** 只做常驻仍有尾波. 改变 CTA 形状可以改变相邻任务的 A/B 重用范围, 代价是 B 面板加宽.

**策略** 对照[本版代码](../../src/intermediate/consumer_unroll.cu#L17), 将 Grid 改为 156 并将 CTA 改为 64x256, 保持 warp N32.

基线 `consumer_unroll` / A+B `22_cta_64x256`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.733% | 3.841% |
| L2 Sector Hit Rate(二级缓存扇区命中率) | 44.921% | 51.146% |
| DRAM Read(显存读取量, GB) | 3.634 | 3.746 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 81 | 93 |

### A+B+C. 常驻 + 宽 CTA + 宽 warp

**观察** 动态 warp 指令 320.537 百万条, 每线程 126 个寄存器.

**分析** 常驻配合宽块仍需多个 warp 读取相同 A 片段. 增加 warp N 有机会减少重复工作, 但会增加累加器数量.

**策略** 对照[本版代码](../../src/intermediate/consumer_unroll.cu#L17), 以 156 个 CTA 循环计算 64x256 输出块, 每 warp 负责 64x64, 保留 HMMA.

基线 `consumer_unroll` / A+B+C `23_warp_n64`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 320.537 | 302.072 |
| Registers per Thread(寄存器/线程) | 126 | 220 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.532% | 9.944% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 96.26% | 96.051% |

### B+C+D. 宽 CTA + 宽 warp + WGMMA SS

**观察** HMMA 利用率 96.26%, 计算管线限流 80.711%.

**分析** 单个 warp 的矩阵路径已接近持续峰值. 64x256 块配合 warp N64 可让四个 warp 共用两个描述符, 代价是组内协作与同步.

**策略** 对照[本版代码](../../src/intermediate/consumer_unroll.cu#L68), 保持 Grid 2048, 同时调整两级分块和矩阵指令. 用 WGMMA 提交和等待协议保护共享数据.

基线 `consumer_unroll` / B+C+D `wgmma_wide`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| HMMA FP16(稠密路径持续峰值, elapsed) | 96.26% | 0% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 0% | 91.903% |
| Registers per Thread(寄存器/线程) | 126 | 163 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.532% | 12.486% |
| Barrier(屏障等待) | 9.286% | 85.072% |

### 组合结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |
|---|---|---:|---:|---:|---|
| A+B | [22_cta_64x256](../../src/intermediate/22_cta_64x256.cu) | 6109.3 | 0.976x | -2.471% | 有回退 |
| A+B+C | [23_warp_n64](../../src/intermediate/23_warp_n64.cu) | 5981.7 | 0.996x | -0.428% | 有回退 |
| B+C+D | [wgmma_wide](../../src/intermediate/wgmma_wide.cu) | 4172.2 | 1.428x | +29.956% | 独立复测通过 |

**选择** 历史选择为 B+C+D. 其计算代码与 [c01_no_grid](../controls/c01_no_grid.md) 一致, 这里独立编译 wgmma_wide 并复测. 下一步才只改变常驻调度.

**历史分支** [wgmma_wide](wgmma_wide.md) 对本版节时 +29.95645%, 加速 1.428x, 仅用于解释原分支.

[计时证据与代码指纹](../mainline/consumer_unroll.md)

## 4. NCU 详细指标

<details>
<summary>展开查看本版 consumer_unroll 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 2048 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 13.128205128205128 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 126 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 83968 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 6490144.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1652597360.8834946 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 10725594.846153846 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 10744909.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 10408659.897435898 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 10408656.871794872 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 10305173.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 10704736.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 96.2598416542549 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 26.575340932797086 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 26.575340932797086 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 27.384545696378403 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.532368099751967 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.700715583841259 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.16827627933709 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.538365035191195 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.925466495371596 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.20767667033300888 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.21857770571987423 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.3948101405078452 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.09870289073100609 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 9.87028907310061 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1027360.8205128205 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 320536576.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.0105355646049043 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.9806745546136095 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 2.204713138953286 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 12.554252116639262 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 12.183277891665032 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 2.4624687530190905 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.002018044063115136 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 2.204713138953286 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 1.2032587726323998 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.797725447558793 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 24.064960413563725 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.746487612775976 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 11.610981609360135 % |
| `dram__bytes_read.sum`(显存读取总量) | 3634369024.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 11.394747342201565 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 559982802230.5823 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 68968192.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.21623426715857 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 113574032.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2155256.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 44.920834397524146 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 68026368.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 393216.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268451840.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268451840.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16779264.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.032849093653296906 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.0245662490052968 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.635805876064099 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 3.755624509387073 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 32.10386908348139 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.042311243742641745 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.010774818886896792 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.1052108533687433 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.013513154066959661 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.01086943174606439 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.011702222699309272 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.0033100461803846275 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.01773896424778874 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 396413 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 315 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 229 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 16651 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 36810 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 319947 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 381 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 120 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 11039 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 101 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 146 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 20 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 10321 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 134 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 191 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
