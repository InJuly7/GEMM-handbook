# W4A8 / mixed / rs - 两级 WGMMA RS

**7183.80 us / 耗时为基线的 58.659% / 加速 1.70478x** 原生 FP8 运算省去 E4M3 到 FP16 的展开, B 仍需从 E2M1 解码到 E4M3, 剩下同步搬运和逐元解码.

[场景路线](README.md) / [上一版](mma.md) / [本版源码](../rs.cu#L99) / [下一版](rs_async.md)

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
| Warpgroup Tile | 64 x 128 x 128 | 实测 Occupancy | 12.49% |
| Pipeline Stages | 2 | 单条 PTX | WGMMA RS 64 x 64 x 32 |

| 指标 | 基线 mma | 本版 | 峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 12275.78 | 7183.80 | - | - |
| 计算吞吐 (TFLOP/s) | 44.78 | 76.53 | 316.29 | 24.20% |
| DRAM 读写带宽 (GB/s) | 77.02 | 113.99 | 4814.30 | 2.37% |

CUDA Event 耗时取正逆序 14 个批均值的合并中位数, 加速比取 1/(1-G), G 为两序配对节时均值. 吞吐按 2MNK 计. DRAM 带宽来自独立 NCU. [峰值估算](../../README.md#计时与复测)采用设备时钟和原生 FP8 QGMMA持续速率估算.

**Roofline** 549,755,813,888 FLOP, 各输入只读一次且输出只写一次至少 136,331,268 B, 强度 4032.50 FLOP/B. 计算 1738.12 us, 访存 28.32 us, 理想下界 1738.12 us. 该下界由计算决定, 未含解码与等待. 实际 DRAM 流量 847.13 MiB, 带宽远未饱和.

### 本版改了什么

[改动位置](../rs.cu#L207)对比[基线 mma](../mma.cu). 每条指令计算转置后的局部结果. B 从寄存器进入左操作数, A 通过共享描述符进入右操作数. 调整寄存器顺序和写回坐标, 不改变预排. 此步同时改变底层算术与舍入, 不能只归因于发射方式.

```diff
- MMA_M16N8K32_F32E4M3E4M3((acc + st_reg_C_r * 16 + st_reg_C_c * 4), a[f % 2][ld_reg_A_r], (r + ld_reg_R_c));
  // ...
+ WGMMA_M64N64K32_F32E4M3E4M3((acc + st_reg_C_r), (r + ld_reg_R_c), desc);
  // ...
+ WGMMA_COMMIT_GROUP();
  // ...
+ WGMMA_WAIT_GROUP(0);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Math Pipe Throttle(数学管线阻塞 PC, %) | 45.93 | 14.48 | 省去 E4M3 到 FP16 的展开 |
| Warp Instructions(动态 warp 指令, M) | 2765.86 | 2149.55 | 一条 QGMMA 覆盖更大输出块 |
| Tensor Active(矩阵管线活跃率, %) | 47.00 | 27.58 | 实际峰值更高, 活跃率不能直接比较 |

## 2. 贪心优化

**当前瓶颈** Tensor 活跃 27.58%, 动态 warp 指令 2149.55 M. 原生 FP8 运算省去 E4M3 到 FP16 的展开, B 仍需从 E2M1 解码到 E4M3, 剩下同步搬运和逐元解码. 下表的 PC 比例均以本次全部 PC 样本为分母, 只用于定位. 仅列实测方向.

### A. 同步 RS 加深到三级

**观察** Long Scoreboard(长依赖 PC, %) 10.95, Registers per Thread(寄存器/线程) 219.

**分析** 同步载入与矩阵指令竞争时间, 扩大预取距离可能隐藏一部分延迟.

**策略** 在[相关位置](../rs.cu#L87)增加一级并相应提前预取, 多占共享内存.

基线 `rs` / A `wgmma`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Long Scoreboard(长依赖 PC, %) | 10.95 | 8.96 |
| Registers per Thread(寄存器/线程) | 219 | 234 |
| Dynamic SMEM(动态共享内存, B/CTA) | 84992 | 110592 |

### B. 两级 RS 异步拷贝

**观察** Long Scoreboard(长依赖 PC, %) 10.95, Barrier(屏障等待 PC, %) 12.14.

**分析** 同步全局加载的依赖可能拖慢后续消费.

**策略** 在[相关位置](../rs.cu#L106)用 cp.async 传面板和尺度, 需要显式提交和等待.

基线 `rs` / B `rs_async`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Long Scoreboard(长依赖 PC, %) | 10.95 | 0.94 |
| Barrier(屏障等待 PC, %) | 12.14 | 12.16 |
| Registers per Thread(寄存器/线程) | 219 | 219 |

### 单项结果

| 方向 | 候选 | 耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| A | `wgmma` | 6752.67 | 1.06641x | +6.227% | 另有更快单项 |
| B | [rs_async](../rs_async.cu) | 6261.75 | 1.15005x | +13.047% | 进入主线 |

**选择** [rs_async](rs_async.md) 进入主线. 同轮过线的还有 wgmma, 其中 rs_async 节时最多. 新输入复测节时 +12.982%. [计时与复测方法](../../README.md#计时与复测).

## 3. NCU 指标详细

<details>
<summary>本版 rs / mixed / KDA 123 项</summary>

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
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7792512.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1601495242.7966616 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 12479670.897435898 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 12542177.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 12120455.78525641 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 12128968.756410256 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 11978446.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 12487103.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 72.38712912722376 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 11.753781044090443 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 11.753781044090443 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 12.093634848654872 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.492903750183858 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.995458400117669 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.23154103247514 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.8962302503568695 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 2.001696546750066 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.8638105900966392 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.8909585737803629 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.272106446642409 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.5684257380833534 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 56.84257380833534 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 6889577.025641026 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 2149548032.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 17.325941664837863 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 16.839050232597256 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 74.48016124540777 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 2.601185904401666 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 2.5280877054686464 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.699814711349205 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 1.1611818567918224 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 74.48016124540777 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 17.326373667236002 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 7.093513624786434 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 6.894172597602913 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 7.089417719995965 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 2.3195342189920076 % |
| `dram__bytes_read.sum`(显存读取总量) | 813285376.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 2.1237069229684025 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 104367548744.23036 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 74993152.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.19582729602360596 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 25415168.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2343536.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 55.94049097548785 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 6557696.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 24137728.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 8667136.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 7081984.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 104876032.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 104876032.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 6557696.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.3884811570415552 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.035436267882274906 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.4528390014726887 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.4290279935863894 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.5086334230900982 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 3.917845719143377e-05 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.00022119108524147775 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.5200403637664854 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.0015930939690252817 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.05296729277664697 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0035856257444958246 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.030335187258026877 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 462061 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 50594 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 4718 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 59438 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 56093 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 66891 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 11 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 33 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 68221 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 6960 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 713 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 4076 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 131188 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 200 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
