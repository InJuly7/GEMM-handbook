# W4A8 / mixed / prmt - 四路字节置换

**2264.17 us / 耗时为基线的 66.873% / 加速 1.49538x** 并行选字节缩短解码, 等待转向同步.

[场景路线](README.md) / [上一版](table.md) / [本版源码](../prmt.cu#L93) / [下一版](ws.md)

## 1. 当前 Kernel 性能

H20-3e, 78 SM. M=4096, N=K=8192. 只计整核, 含解码和写回, 不含预排与校验. 计时前后检查全量输出, mixed 对同路径金样逐位一致, 对 FP32 最大绝对误差 1.432907, 相对 L2 0.00187783. unit 零误差.

**计算定义** `C = A × dequant(B).T`, FP32 累加. [输入驱动](../../benchmark.hpp#L64)将每 32 个 K 元素的指数存为 e=1..12. 解码乘 2^(e-6), 尾处理乘 2^6 和 BS2, 合计 2^(e-12).

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | M x K | E4M3 | 行主序 |
| `B` | 输入 | N x K | E2M1 | [预排](../../benchmark.hpp#L94)后每字含 8 个值 |
| `BS` | 输入 | K/32 x N | uint8 | 每 64 列内按 8 x 8 转置 |
| `AS` | 输入 | M | FP32 | 行尺度固定为 1 |
| `BS2` | 输入 | 1 | FP32 | mixed 全局尺度 2^-12 |
| `C` | 输出 | M x N | FP16 | 行主序 |

**执行分工** 256 个线程同时搬运和计算. 每块沿 K 处理 64 个面板. 每面板每个搬运线程取 A 2 x 16 个值和 B 4 x 32 个值, 前 64 个搬运线程各取 16 个指数. 两个 warpgroup 各计算 64 x 128, B 在寄存器, A 由共享内存描述符寻址. 每个计算线程每 K32 解码 32 个权重, 最终写 64 个 FP16.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 2048 / 256 | 寄存器/线程 | 206 |
| CTA Tile | 64 x 256 x 128 | SMEM/CTA (静态 + 动态) | 0 + 108 KiB |
| Warpgroup Tile | 64 x 128 x 128 | 实测 Occupancy | 12.48% |
| Pipeline Stages | 3 | 单条 PTX | WGMMA RS 64 x 64 x 32 |

| 指标 | 基线 table | 本版 | 峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 3385.84 | 2264.17 | - | - |
| 计算吞吐 (TFLOP/s) | 162.37 | 242.81 | 316.29 | 76.77% |
| DRAM 读写带宽 (GB/s) | 261.00 | 345.74 | 4814.30 | 7.18% |

CUDA Event 耗时取正逆序 14 个批均值的合并中位数, 加速比取 1/(1-G), G 为两序配对节时均值. 吞吐按 2MNK 计. DRAM 带宽来自独立 NCU. [峰值估算](../../README.md#计时与复测)采用设备时钟和原生 FP8 QGMMA持续速率估算.

**Roofline** 549,755,813,888 FLOP, 各输入只读一次且输出只写一次至少 136,331,268 B, 强度 4032.50 FLOP/B. 计算 1738.12 us, 访存 28.32 us, 理想下界 1738.12 us. 该下界由计算决定, 未含解码与等待. 实际 DRAM 流量 812.49 MiB, 带宽远未饱和.

### 本版改了什么

[改动位置](../prmt.cu#L18)对比[基线 table](../table.cu). 0x77777777 让每个半字节只留下三位索引, 避免 PRMT 的符号扩展. 两次 __byte_perm 各选 4 字节再合入符号. 例如 e=6 时索引 1 选出 0x30, 表示 0.5.

```diff
- const unsigned byte = ((m < 4 ? lo : hi) >> (8 * (m & 3))) & 255u;
  // ...
+ const unsigned sel = w & 0x77777777u;
  // ...
- packed |= byte << (8 * j);
  // ...
- r[st_reg_R_c] = packed | (((h == 0) ? w << 4 : w) & 0x80808080u);
  // ...
+ r[st_reg_R_c] = __byte_perm(lo, hi, sel) | ((w << 4) & 0x80808080u);
  // ...
+ r[st_reg_R_c + 1] = __byte_perm(lo, hi, sel >> 16) | (w & 0x80808080u);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Warp Instructions(动态 warp 指令, M) | 977.58 | 356.82 | 一次选择四字节 |
| Tensor Active(矩阵管线活跃率, %) | 56.71 | 85.08 | 解码更短, 矩阵利用率上升 |
| Registers per Thread(寄存器/线程) | 202 | 206 | 表与选择器需同时存活 |

## 2. 贪心优化

**当前瓶颈** Tensor 活跃 85.08%, 动态 warp 指令 356.82 M. 并行选字节缩短解码, 等待转向同步. 下表的 PC 比例均以本次全部 PC 样本为分母, 只用于定位. 仅列实测方向.

### A. 常驻 CTA

**观察** Grid Size(网格 CTA 数) 2048, Warp Instructions(动态 warp 指令, M) 356.82.

**分析** 2048 个块重复进入准备和收尾阶段.

**策略** 在[相关位置](../prmt.cu#L296)改为每 SM 一个 CTA 循环取块, 牺牲部分调度自由度.

基线 `prmt` / A `grid`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Grid Size(网格 CTA 数) | 2048 | 78 |
| Warp Instructions(动态 warp 指令, M) | 356.82 | 349.59 |
| Barrier(屏障等待 PC, %) | 62.56 | 63.15 |

### B. 展开消费循环

**观察** Warp Instructions(动态 warp 指令, M) 356.82, Barrier(屏障等待 PC, %) 62.56.

**分析** 每个面板都要维护环形槽号与循环依赖.

**策略** 在[相关位置](../prmt.cu#L240)展开三个槽位以简化索引, 静态指令体积可能增大.

基线 `prmt` / B `unroll`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, M) | 356.82 | 330.45 |
| Barrier(屏障等待 PC, %) | 62.56 | 65.36 |
| Registers per Thread(寄存器/线程) | 206 | 205 |

### C. 拆开发射与等待

**观察** Tensor Active(矩阵管线活跃率, %) 85.08, Barrier(屏障等待 PC, %) 62.56.

**分析** 提前发射可能让下一片段的加载与矩阵计算重叠.

**策略** 在[相关位置](../prmt.cu#L231)把 issue 提到读取下一片段之前, 延后 finish, 增加在途依赖.

基线 `prmt` / C `wait`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Tensor Active(矩阵管线活跃率, %) | 85.08 | 90.07 |
| Barrier(屏障等待 PC, %) | 62.56 | 58.52 |
| Long Scoreboard(长依赖 PC, %) | 1.30 | 1.10 |

### D. 独立生产组

**观察** Tensor Active(矩阵管线活跃率, %) 85.08, Barrier(屏障等待 PC, %) 62.56.

**分析** 同一组线程既备料又计算, 会在面板交接处相互等待.

**策略** 在[相关位置](../prmt.cu#L167)用 128 个额外线程和 mbarrier 负责面板, 增加角色间协调与调度成本.

基线 `prmt` / D `ws`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Tensor Active(矩阵管线活跃率, %) | 85.08 | 92.77 |
| Barrier(屏障等待 PC, %) | 62.56 | 46.46 |
| Long Scoreboard(长依赖 PC, %) | 1.30 | 26.31 |

### 单项结果

| 方向 | 候选 | 耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| A | `grid` | 2249.37 | 1.00631x | +0.627% | 未过线 |
| B | `unroll` | 2191.67 | 1.03309x | +3.203% | 另有更快单项 |
| C | `wait` | 2139.38 | 1.05826x | +5.506% | 另有更快单项 |
| D | [ws](../ws.cu) | 2077.34 | 1.08991x | +8.249% | 进入主线 |

**选择** [ws](ws.md) 进入主线. 同轮过线的还有 unroll, wait, 其中 ws 节时最多. 新输入复测节时 +8.312%. [计时与复测方法](../../README.md#计时与复测).

## 3. NCU 指标详细

<details>
<summary>本版 prmt / mixed / KDA 123 项</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 2048 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 26.256410256410255 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 206 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 111616 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 2464192.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1641474615.364637 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 4044908.6153846155 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 4050388.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 3921498.605769231 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 3923786.7435897435 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 3877151.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 4037168.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 85.08177890691276 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 28.287616665499005 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 28.287616665499005 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 29.160816281848817 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.484163312709244 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.989864520133916 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.220707216745875 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.894774620615539 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 1.998491092288424 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.338794071126156 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.3492315407138492 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 1.165864035202049 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.29163658501776407 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 29.163658501776407 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1143650.4615384615 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 356818944.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 5.846450671281484 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 5.671382921674323 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 31.961756880289432 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 7.002089942118513 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.792417407851679 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.499440463984546 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.997286667406446 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 31.961756880289432 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 5.847787112479511 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 21.927033947184576 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 21.27044472672819 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 21.87283036840311 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 7.035201533827201 % |
| `dram__bytes_read.sum`(显存读取总量) | 782700800.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 6.463297210983432 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 317629795080.9028 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 69257216.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.57190432284377 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 24459400.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2164288.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 61.70121589371133 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17580032.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 8667136.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 104876032.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 104876032.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 6557696.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.08944430704540285 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.3301012235965714 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.6398128815625941 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 4.295291117554405 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.13411657120777637 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.00044998372959187036 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0016605283261819318 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.16165683772141107 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.04118276103063944 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.08598546927224575 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.023534367935785405 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.016806269996941424 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 149412 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 1935 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 7177 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 13829 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 93477 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 3015 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 10 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 29 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 3526 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1870 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 689 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 372 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 21855 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 898 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
