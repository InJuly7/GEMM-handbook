# FP16 GEMM / 4096x8192x8192 均匀随机输入 / wgmma_panel / B 共享面板与 WGMMA SS

**4180.2 us / 耗时为基线的 69.56% / 加速 1.438x** 保持行主序输入. 用共享描述符取代显式片段加载.

[场景路线](README.md) / [上一版](next_a.md) / [下一版](grid_312.md) / [本版源码](../wgmma_panel.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**配对** combo 节时 +30.44385%, 换输入重编译后 fresh 节时 +30.50488%. 两轮主测与保护组均通过. 上一版时间取本次配对批, 可能与其自身页面不同.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../wgmma_panel.cu#L39)** 256 线程按 16 B 搬运 A/B, cp.async 提交后等待并在 CTA 内同步. 两个 warpgroup 沿 M 各算 64 行, 每个 K32 发两条 K16 WGMMA SS. 等待组完成后复用共享槽. 每 warp 写 16 行, 每线程持有 32 对 FP16. 一个 CTA 负责一个输出块.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 58 |
| CTA Tile | 128x128x32 | SMEM/CTA | 32 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 16x128 输出片段 | 实测 Occupancy | 48.478% |
| [单条 WGMMA](../wgmma_panel.cu#L20) | 64x128x16 | Warpgroup Tile | 64x128x32 |
| Pipeline Stages | 2 | 计算路径 | HGMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6009.7 | 4180.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 91.48 | 131.51 | 158.15 | 83.16% |
| DRAM 读写带宽 (GB/s) | 560.49 | 260.64 | 4814.30 | 5.41% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/wgmma_panel.md)估算, HGMMA FP16 每 SM 每周期 1024 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 3476.2 us, 访存 55.8 us, 下界 3476.2 us. 实际 DRAM 读写为最低量的 4.42 倍, 带宽仅占峰值 5.41%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../wgmma_panel.cu#L50)相对基线 [next_a](../next_a.cu) 的差分节选.

```diff
@@ B 共享布局 @@
- next_a.cu#L39  constexpr int LDB = 136;
+ wgmma_panel.cu#L51  return (n / 64) * 1024 + k * 64 + ((n % 64) ^ ((k % 8) * 8));
@@ 取数与计算 @@
- next_a.cu#L73  LDMATRIX_X2_T(rb[j][0], rb[j][1], addr);
- next_a.cu#L81  HMMA16816(acc[i][j][0], acc[i][j][1], ra[i][0], ra[i][1], ra[i][2], ra[i][3], rb[j][0], rb[j][1], acc[i][j][0], acc[i][j][1]);
+ wgmma_panel.cu#L80  uint64_t db = (1ull << 62) | (64ull << 32) | (128ull << 16) | (b >> 4);
+ wgmma_panel.cu#L81  WGMMA_M64N128K16_F16F16F16(acc, da, db);
@@ 等待 @@
+ wgmma_panel.cu#L84  WGMMA_WAIT_GROUP(0);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 0% | 原 warp MMA 路径退出 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 0% | 91.556% | 整核走 warpgroup 指令, 两条路径的峰值不同 |
| Warp Instructions(动态 warp 指令, 百万条) | 409.289 | 185.336 | 省去独立的片段加载和多次小 MMA |
| Registers per Thread(寄存器/线程) | 82 | 58 | A/B 不再显式持有寄存器片段 |
| Barrier(屏障等待) | 23.434% | 90.249% | 协作同步占等待样本的比例增加 |

两项合用节时 +30.444%. 指令量下降, 代价是发射和等待必须由整个 warpgroup 协作.

## 2. 贪心优化

以下用本轮同卡实测和新采 NCU. 耗时取正逆两序共 14 批合并中位数, G 和加速比按两序配对. 不同批次不混算. 横线表示未独立复测. 等待占比以全部 PC 样本为分母.

**当前瓶颈** SM 活跃周期极差 14.282%, HGMMA 利用率 91.556%. 先减小各 SM 的负载差异.

### A. 常驻 78 个 CTA

**观察** SM 极差 14.282%, 驻留率 48.478%.

**分析** 固定工作队列可减少短 CTA 交接, 数量过少会限制并发.

**策略** 对照[本版代码](../wgmma_panel.cu#L41), 按每 SM 平均 1 个 CTA 启动, 网格步长领取完整块.

基线 `wgmma_panel`, 优化版 `grid_78`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 14.282% | 5.614% |
| Achieved Occupancy(实测活跃 warp 占比) | 48.478% | 12.499% |
| Registers per Thread(寄存器/线程) | 58 | 62 |
| Long Scoreboard(长依赖等待) | 3.616% | 25.123% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 78.112% |

### B. 常驻 156 个 CTA

**观察** SM 极差 14.282%, 驻留率 48.478%.

**分析** 固定工作队列可减少短 CTA 交接, 数量过少会限制并发.

**策略** 对照[本版代码](../wgmma_panel.cu#L41), 按每 SM 平均 2 个 CTA 启动, 网格步长领取完整块.

基线 `wgmma_panel`, 优化版 `grid_156`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 14.282% | 4.556% |
| Achieved Occupancy(实测活跃 warp 占比) | 48.478% | 24.838% |
| Registers per Thread(寄存器/线程) | 58 | 62 |
| Long Scoreboard(长依赖等待) | 3.616% | 2.861% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 94.482% |

### C. 常驻 234 个 CTA

**观察** SM 极差 14.282%, 驻留率 48.478%.

**分析** 固定工作队列可减少短 CTA 交接, 数量过少会限制并发.

**策略** 对照[本版代码](../wgmma_panel.cu#L41), 按每 SM 平均 3 个 CTA 启动, 网格步长领取完整块.

基线 `wgmma_panel`, 优化版 `grid_234`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 14.282% | 3.846% |
| Achieved Occupancy(实测活跃 warp 占比) | 48.478% | 36.785% |
| Registers per Thread(寄存器/线程) | 58 | 62 |
| Long Scoreboard(长依赖等待) | 3.616% | 1.709% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 95.512% |

### D. 常驻 312 个 CTA

**观察** SM 极差 14.282%, 驻留率 48.478%.

**分析** 固定工作队列可减少短 CTA 交接, 数量过少会限制并发.

**策略** 对照[本版代码](../wgmma_panel.cu#L41), 按每 SM 平均 4 个 CTA 启动, 网格步长领取完整块.

基线 `wgmma_panel`, 优化版 `grid_312`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 14.282% | 3.814% |
| Achieved Occupancy(实测活跃 warp 占比) | 48.478% | 48.288% |
| Registers per Thread(寄存器/线程) | 58 | 62 |
| Long Scoreboard(长依赖等待) | 3.616% | 1.623% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 95.766% |

### E. 展开两次

**观察** warp 指令 185.336 百万条, HGMMA 为 91.556%.

**分析** 减少循环控制可能提高发射率, 也可能增大代码.

**策略** 对照[本版代码](../wgmma_panel.cu#L94), 展开 K32 外循环两次, 复查实际指令量.

基线 `wgmma_panel`, 优化版 `wg_unroll`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 185.336 | 185.336 |
| Registers per Thread(寄存器/线程) | 58 | 58 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 91.41% |

### F. CTA 分条

**观察** L2 命中 77.52%, DRAM 读 1.119 GB.

**分析** 缩短 B 重用距离, 代价是网格解码.

**策略** 对照[本版代码](../wgmma_panel.cu#L41), 沿 N 每 2048 列分条.

基线 `wgmma_panel`, 优化版 `wg_stripe`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| L2 Sector Hit Rate(二级缓存扇区命中率) | 77.52% | 90.297% |
| DRAM Read(显存读取量, GB) | 1.119 | 0.623 |
| Registers per Thread(寄存器/线程) | 58 | 60 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 91.429% |

### 单项结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| A | [grid_78](../../experiments/report/reselection/patches/grid_78.patch) | schedule | 4178.0 | 5157.2 | -23.406% | 0.8103x | - | 有回退 |
| B | [grid_156](../../experiments/report/reselection/patches/grid_156.patch) | schedule | 4178.0 | 4079.9 | +2.341% | 1.0240x | +2.81927% | 两轮过线 |
| C | [grid_234](../../experiments/report/reselection/patches/grid_234.patch) | schedule | 4178.0 | 4020.3 | +3.781% | 1.0393x | +4.12010% | 两轮过线 |
| D | [grid_312](../grid_312.cu) | schedule | 4178.0 | 4009.8 | +4.025% | 1.0419x | +4.31892% | 进入主线 |
| E | [wg_unroll](../../experiments/report/reselection/patches/wg_unroll.patch) | schedule | 4178.0 | 4178.0 | +0.001% | 1.0000x | - | 主测收益不足 |
| F | [wg_stripe](../../experiments/report/reselection/patches/wg_stripe.patch) | schedule | 4178.0 | 4180.1 | -0.060% | 0.9994x | - | 主测收益不足 |

**选择** 仅改常驻调度, D 两轮均领先, 进入 [grid_312](grid_312.md). C 和 D 只是同一调度参数的不同取值, 不把两者间的小差额单列为一步.

[实测明细、反向消融和预排分支](../../experiments/report/reselection/README.md)

[计时证据与代码指纹](../../experiments/report/mainline/wgmma_panel.md)

## 3. NCU 详细指标

<details>
<summary>展开查看本版 wgmma_panel 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 6.564102564102564 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 58 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 33792 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4551712.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1651637703.3182578 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7517779.153846154 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7549245.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 7037147.605769231 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 7032901.692307692 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6424523.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7494971.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 91.55576759308012 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 49.59127437618503 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 49.59127437618503 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 53.01030286342837 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 48.47755082538497 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 31.025632528246376 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 34.05565049515288 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 29.185989081079807 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.75601585493246 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.11978732488819487 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.13664243723006153 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.33785487221625554 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.08441537105105476 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 8.441537105105477 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 594025.0256410256 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 185335808.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.5508410749495287 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 1.4508158057466691 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 3.5466996177228025 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.215311077457812 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 5.8144394641479415 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.565673191915832 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 3.097202108276671 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 3.5466996177228025 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.0272188341299806 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.46700064706122 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 22.88894189827003 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.408910696202025 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 5.303608698215729 % |
| `dram__bytes_read.sum`(显存读取总量) | 1119153920.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 5.003161183893696 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 245875380516.16623 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67206912.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.30044751432203304 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 34973560.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2100216.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 5.291339800908015 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 77.52019487577715 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 3.199648857116699 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 87.0566315427636 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 8388608.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 8588992.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 259846464.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4194959.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 3.1556097764133826 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.054385695244189416 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9425029192995469 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 83.3385527926067 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.15801324181228246 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 1.6996024134879761 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.8364424536022411 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.4172423906956772 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.03487904377015863 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.2378668962133256 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.09281803833418918 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.047953721375232496 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 2.7754165365263023e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 268003 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 9692 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 132 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 2910 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 241869 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 452 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 4717 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 2756 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1240 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 663 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 265 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 171 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 3010 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 105 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
