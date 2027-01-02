# W4A8 / mixed / ws - 独立生产组

**2077.34 us / 耗时为基线的 91.751% / 加速 1.08991x** 生产和计算并行, 下一轮常驻与展开的收益接近门槛.

[场景路线](README.md) / [上一版](prmt.md) / [本版源码](../ws.cu#L100)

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

**执行分工** 末 128 线程搬运, 前 256 个线程计算. 每块沿 K 处理 64 个面板. 每面板每个搬运线程取 A 4 x 16 个值和 B 8 x 32 个值, 前 64 个搬运线程各取 16 个指数. 两个 warpgroup 各计算 64 x 128, B 在寄存器, A 由共享内存描述符寻址. 每个计算线程每 K32 解码 32 个权重, 最终写 64 个 FP16.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 2048 / 384 | 寄存器/线程 | 160 |
| CTA Tile | 64 x 256 x 128 | SMEM/CTA (静态 + 动态) | 0 + 109 KiB |
| Warpgroup Tile | 64 x 128 x 128 | 实测 Occupancy | 18.71% |
| Pipeline Stages | 3 | 单条 PTX | WGMMA RS 64 x 64 x 32 |

| 指标 | 基线 prmt | 本版 | 峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 2264.17 | 2077.34 | - | - |
| 计算吞吐 (TFLOP/s) | 242.81 | 264.64 | 316.29 | 83.67% |
| DRAM 读写带宽 (GB/s) | 345.74 | 369.01 | 4814.30 | 7.66% |

CUDA Event 耗时取正逆序 14 个批均值的合并中位数, 加速比取 1/(1-G), G 为两序配对节时均值. 吞吐按 2MNK 计. DRAM 带宽来自独立 NCU. [峰值估算](../../README.md#计时与复测)采用设备时钟和原生 FP8 QGMMA持续速率估算.

**Roofline** 549,755,813,888 FLOP, 各输入只读一次且输出只写一次至少 136,331,268 B, 强度 4032.50 FLOP/B. 计算 1738.12 us, 访存 28.32 us, 理想下界 1738.12 us. 该下界由计算决定, 未含解码与等待. 实际 DRAM 流量 793.83 MiB, 带宽远未饱和.

### 本版改了什么

[改动位置](../ws.cu#L89)对比[基线 prmt](../prmt.cu). 用空槽和满槽两套 mbarrier 交接. 最后 128 线程搬运, 前 256 线程计算并在消费后归还槽位. 两组各设 160 个寄存器上限, 没有独立调优寄存器比例.

```diff
- constexpr int Threads = 256, MathThreads = 256, LoadThreads = 256;
  // ...
+ constexpr int Threads = 384, MathThreads = 256, LoadThreads = 128;
  // ...
- CP_ASYNC_COMMIT_GROUP();
  // ...
+ CP_ASYNC_MBARRIER(full(stage));
  // ...
- CP_ASYNC_WAIT_GROUP(Stages - 2);
  // ...
+ auto wait_stage = [&](int p) { MBARRIER_WAIT(full(p % Stages), phase(round, p)); };
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Tensor Active(矩阵管线活跃率, %) | 85.08 | 92.77 | 独立生产与计算重叠 |
| Barrier(屏障等待 PC, %) | 62.56 | 46.46 | 减少全体等待 |
| Long Scoreboard(长依赖 PC, %) | 1.30 | 26.31 | 生产组仍要等待全局数据或槽位 |

## 2. 贪心优化

**当前瓶颈** Tensor 活跃 92.77%, 动态 warp 指令 361.84 M. 生产和计算并行, 下一轮常驻与展开的收益接近门槛. 下表的 PC 比例均以本次全部 PC 样本为分母, 只用于定位. 仅列实测方向.

### A. 常驻生产和消费组

**观察** Grid Size(网格 CTA 数) 2048, Tensor Active(矩阵管线活跃率, %) 92.77.

**分析** 每块要初始化屏障和角色, 跨块复用可能降低开销.

**策略** 在[相关位置](../ws.cu#L324)让 78 个 CTA 常驻, 维护跨输出块的相位.

基线 `ws` / A `ws_grid`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Grid Size(网格 CTA 数) | 2048 | 78 |
| Tensor Active(矩阵管线活跃率, %) | 92.77 | 94.06 |
| Long Scoreboard(长依赖 PC, %) | 26.31 | 28.98 |

### B. 展开计算组循环

**观察** Warp Instructions(动态 warp 指令, M) 361.84, Barrier(屏障等待 PC, %) 46.46.

**分析** 生产组独立后, 消费者仍需循环推进槽位.

**策略** 在[相关位置](../ws.cu#L249)让消费者展开三级槽位, 可能增加指令缓存压力.

基线 `ws` / B `ws_unroll`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, M) | 361.84 | 333.07 |
| Barrier(屏障等待 PC, %) | 46.46 | 48.17 |
| Registers per Thread(寄存器/线程) | 160 | 160 |

### 单项结果

| 方向 | 候选 | 耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| A | `ws_grid` | 2053.73 | 1.01007x | +0.997% | 未稳定过线 |
| B | `ws_unroll` | 2077.42 | 0.99990x | -0.010% | 未稳定过线 |

**选择** 常驻单项在门槛附近波动, 展开单项未过线. 保留本版, 检查两者能否协同.

## 3. 协同优化

### A. 常驻调度 + 消费展开

**观察** Warp Instructions(动态 warp 指令, M) 361.84, Tensor Active(矩阵管线活跃率, %) 92.77.

**分析** 常驻复用屏障, 消费展开减少循环指令, 两者可能同时减少交接开销.

**策略** 在[相关位置](../ws.cu#L249)保留生产组, 同时让 78 个 CTA 常驻并展开消费循环, 需控制相位和代码体积.

基线 `ws` / A `ws_grid_unroll`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, M) | 361.84 | 325.25 |
| Tensor Active(矩阵管线活跃率, %) | 92.77 | 94.05 |
| Long Scoreboard(长依赖 PC, %) | 26.31 | 28.94 |

### 组合结果

| 方向 | 候选 | 耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| A | `ws_grid_unroll` | 2050.93 | 1.01283x | +1.266% | 去项复测未通过 |

**选择** 组合的整体收益通过初筛, 但换输入后去掉展开只慢 0.0317% / 0.1317%, A/A 噪声 0.1304%. 无法稳定确认展开必要, 组合未进入主线. 下一步可单独测减轻生产组长依赖的载入方式.

## 4. NCU 指标详细

<details>
<summary>本版 ws / mixed / KDA 123 项</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 384 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 2048 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 384 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 26.256410256410255 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 160 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 112640 byte/block |
| `launch__thread_count`(启动线程总数) | 786432 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 5.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 2255744.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1644632308.2488356 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 3709869.4615384615 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 3720184.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 3589177.4166666665 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 3590528.564102564 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 3550190.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 3697912.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 92.76553368810565 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 30.200848037302908 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 30.200848037302908 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 31.204654647875785 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 18.75 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 18.709794405654037 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 11.974268419618584 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 12.332369234630365 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 11.839649021320438 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 2.994707636718925 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.3613518628224644 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.3714633870727436 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 1.291990849943713 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.32312014096466146 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 32.31201409646614 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1159732.5128205128 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 361836544.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.996134210258212 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 6.8263929771814045 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 6.606798225238543 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 32.01347956668961 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.912682679517494 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.690312118176749 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 2.0848955214893223 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 8.85529788507533 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 32.01347956668961 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 6.827124424377658 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 23.96221157753404 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.191383422026412 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 23.84817064784552 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 7.508854844836072 % |
| `dram__bytes_read.sum`(显存读取总量) | 765258240.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 6.903218005430036 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 339248709073.37006 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67138048.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.6056368394060363 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 23914320.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2098064.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 56.94921382895759 % |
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
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 2.454051263567279 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.24898563299744406 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.7961534194854553 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 4.305371016291623 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.06784280611284381 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.0017782569124679955 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0036093911553883255 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.11809899571487177 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.029915491341582418 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.10953633106222165 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.025804084750977153 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.05053581237631879 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 2.263999848771885e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 136744 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 35979 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 3576 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 11844 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 63538 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 962 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 24 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 55 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1734 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1612 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 678 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 755 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 14828 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 405 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
