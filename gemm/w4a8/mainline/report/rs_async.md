# W4A8 / mixed / rs_async - 两级异步拷贝

**6261.75 us / 耗时为基线的 86.953% / 加速 1.15005x** 共享载入绕过寄存器, 仍需等待整个面板就绪.

[场景路线](README.md) / [上一版](rs.md) / [本版源码](../rs_async.cu#L103) / [下一版](async_copy.md)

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
| Grid / Block | 2048 / 256 | 寄存器/线程 | 219 |
| CTA Tile | 64 x 256 x 128 | SMEM/CTA (静态 + 动态) | 0 + 83 KiB |
| Warpgroup Tile | 64 x 128 x 128 | 实测 Occupancy | 12.50% |
| Pipeline Stages | 2 | 单条 PTX | WGMMA RS 64 x 64 x 32 |

| 指标 | 基线 rs | 本版 | 峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 7183.80 | 6261.75 | - | - |
| 计算吞吐 (TFLOP/s) | 76.53 | 87.80 | 316.29 | 27.76% |
| DRAM 读写带宽 (GB/s) | 113.99 | 120.19 | 4814.30 | 2.50% |

CUDA Event 耗时取正逆序 14 个批均值的合并中位数, 加速比取 1/(1-G), G 为两序配对节时均值. 吞吐按 2MNK 计. DRAM 带宽来自独立 NCU. [峰值估算](../../README.md#计时与复测)采用设备时钟和原生 FP8 QGMMA持续速率估算.

**Roofline** 549,755,813,888 FLOP, 各输入只读一次且输出只写一次至少 136,331,268 B, 强度 4032.50 FLOP/B. 计算 1738.12 us, 访存 28.32 us, 理想下界 1738.12 us. 该下界由计算决定, 未含解码与等待. 实际 DRAM 流量 782.18 MiB, 带宽远未饱和.

### 本版改了什么

[改动位置](../rs_async.cu#L136)对比[基线 rs](../rs.cu). 为 A, B, BS 和行/全局尺度统一启用 cp.async. 每组提交后按级数等待并同步 CTA. 本次整体切换搬运协议, 未分别归因各张量.

```diff
- *reinterpret_cast<uint4 *>(st_smem_B) = *reinterpret_cast<const uint4 *>(ld_gmem_B);
  // ...
+ CP_ASYNC_CA(st_smem_B, ld_gmem_B, 16);
  // ...
+ CP_ASYNC_COMMIT_GROUP();
  // ...
- auto wait_stage = [&](int p) { __syncthreads(); };
  // ...
+ CP_ASYNC_WAIT_GROUP(Stages - 2);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Long Scoreboard(长依赖 PC, %) | 10.95 | 0.94 | LDGSTS 绕过加载中转 |
| Barrier(屏障等待 PC, %) | 12.14 | 12.16 | 异步拷贝仍需整块同步 |
| Registers per Thread(寄存器/线程) | 219 | 219 | 保留同样的计算片段 |

## 2. 贪心优化

**当前瓶颈** Tensor 活跃 30.71%, 动态 warp 指令 2142.35 M. 共享载入绕过寄存器, 仍需等待整个面板就绪. 下表的 PC 比例均以本次全部 PC 样本为分母, 只用于定位. 仅列实测方向.

### A. 三级异步流水

**观察** Barrier(屏障等待 PC, %) 12.16, Registers per Thread(寄存器/线程) 219.

**分析** 两级版 wait_group 0 要等完全部组, 可减少等待范围.

**策略** 在[相关位置](../rs_async.cu#L177)引入第三槽并调整预取时机, 允许一组在途, 代价是多占共享和寄存器.

基线 `rs_async` / A `async_copy`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Barrier(屏障等待 PC, %) | 12.16 | 8.55 |
| Registers per Thread(寄存器/线程) | 219 | 231 |
| Dynamic SMEM(动态共享内存, B/CTA) | 84992 | 110592 |

### 单项结果

| 方向 | 候选 | 耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| A | [async_copy](../async_copy.cu) | 5835.84 | 1.07294x | +6.798% | 进入主线 |

**选择** [async_copy](async_copy.md) 进入主线. 本轮只实测了这一项. 新输入复测节时 +6.747%. [计时与复测方法](../../README.md#计时与复测).

## 3. NCU 指标详细

<details>
<summary>本版 rs_async / mixed / KDA 123 项</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 2048 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 26.256410256410255 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 219 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 86016 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 6823904.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1642365711.580636 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 11207345.948717948 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 11241622.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 10884588.75 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 10885294.641025642 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 10765625.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 11186539.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 80.38355575628268 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 10.609020948650137 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 10.609020948650137 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 10.92289844875664 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.496636697667237 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.997847486507031 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.219319453494363 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.90986618547675 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 1.9994755935342117 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.99056922191703 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 1.0200570049098088 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.523219762980586 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.6308460336662367 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 63.08460336662367 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 6866497.641025641 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 2142347264.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 19.19247013492027 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 18.640960425745668 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 82.76177610786603 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 2.5278799385925717 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 2.4552394540712554 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.5366324713055421 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 1.2938499991040606 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 82.76177610786603 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 19.192928380763874 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 7.90396658662227 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 7.676840308302184 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 7.894250824845899 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 2.445706074622128 % |
| `dram__bytes_read.sum`(显存读取总量) | 753424128.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 2.2466522163379468 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 110409543862.28177 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 66753536.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.19905385828418135 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 23544504.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2086048.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 59.584806188273866 % |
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
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.028885035594181704 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.030630730595889104 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.4582841425985993 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.3842812610460585 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.5422533709427122 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.0016542191956080666 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0006073444034407916 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.5702310949789122 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.006912563119627189 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.059058885211270604 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0046333511263974515 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.040823603621934254 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 414568 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 3877 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 4071 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 60164 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 50428 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 70557 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 216 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 71 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 74183 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 7753 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 721 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 5414 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 130781 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 893 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
