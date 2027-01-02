# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / mma_prepacked / 切换到预排 B 的 MMA (回退)

**7073.5 us / 耗时为基线的 117.59% / 加速 0.850x** 相对 next_a 回退. 未通过性能准入, 归档为失败实验.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](../../../mainline/report/next_a.md) / [本版源码](../../src/intermediate/mma_prepacked.cu) / [原始顺序](README.md)

**失败实验** 以 `next_a` 为基线, 同卡实测节时 -17.59176%, 新输入复测 -17.61170%. 小整数保护组也回退. 仅计 GEMM, 不计 B 预排. 该多变量改写已撤出主线. [正逆序和 A/A](../mainline/mma_prepacked.md). **归档原因** 预排分支超过本轮独立变量上限或未过线. 本页加速比仅对应页首配对基线. 现行路线与候选比较见 [next_a 重选](../reselection/README.md).

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | packed 物理布局 [8192, 8192] 按 [N, K] 连续 |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |
| `scale` | 辅助输入 | [8192] | FP16 | 实际读取每列系数, 均为 1 |
| `locks` | 工作区 | [65536] | int32 | 已分配, 未启用 Stream-K |

B 预排与工作区初始化在计时外, GEMM 内的写回计入耗时.

**[执行分工](../../src/intermediate/mma_prepacked.cu#L73)** 每个 CTA 负责一个输出块. 256 个线程搬运和计算, 每 K32 每线程各搬 2 个 A 和 B 的 16 B 向量. 8 个 warp 排成 2x4, 每 warp 计算 64x32, 每线程累加 64 个 FP16 元素. cp.async.cg 提交后等待所需的组并做 CTA 同步, 再以 ldmatrix.x4 和 x2 取 A 和 B 供 HMMA16816 使用.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 2048x1x1 / 256x1x1 | 寄存器/线程 | 114 |
| CTA Tile | 128x128x32 | SMEM/CTA | 65 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 24.524% |
| Pipeline Stages | 2 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6015.3 | 7073.5 | - | - |
| 有效计算吞吐 (TFLOP/s) | 91.39 | 77.72 | 105.43 | 73.72% |
| DRAM 读写带宽 (GB/s) | 564.75 | 483.23 | 4814.30 | 10.04% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/mma_prepacked.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 仅估算矩阵主数据, 忽略 scale 和工作区流量. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.66 倍, 带宽仅占峰值 10.04%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/mma_prepacked.cu#L102)相对基线 [next_a](../../../mainline/next_a.cu) 的差分节选.

```diff
@@ 计时外预排 B @@
+ packed.hpp#L21  dst[n * K + k] = src[i];
@@ 计时内取 B @@
- next_a.cu#L57  const half *ld_gmem_B = B + ld_gmem_B_r * N + col + ld_gmem_B_c;
- next_a.cu#L59  CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)), ld_gmem_B, 16);
+ mma_prepacked.cu#L102  const unsigned src = col * 1024 + k;
+ mma_prepacked.cu#L103  CP_ASYNC_CG(addr, reinterpret_cast<const int4 *>(B) + src);
@@ B 片段 @@
- next_a.cu#L86  LDMATRIX_X2_T(rb[st_reg_B_c][0], rb[st_reg_B_c][1], ld_smem_B);
+ mma_prepacked.cu#L45  LDMATRIX_X2(b[j], stage + BM * 64 + (slab * BN + row) * 16);
@@ 输出 @@
- next_a.cu#L144  *reinterpret_cast<uint32_t *>(C + st_gmem_C) = acc[ld_reg_C_r][ld_reg_C_c][0];
+ mma_prepacked.cu#L157  half2 factor = weights[col * 4 + lane % 4];
+ mma_prepacked.cu#L176  *dest = val;
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Sectors(全局读, 百万扇区) | 268.435 | 402.67 | B 改为按列连续存放, 相邻 lane 跨列取数 |
| LDGSTS via L1(经 L1, 百万条) | 16.777 | 0 | 原先两路 cp.async.ca 允许经过 L1 |
| LDGSTS Bypass(绕 L1, 百万条) | 0 | 16.779 | 本版用 cp.async.cg 绕过 L1 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 65 | 两级流水之外增加独立写回区和通道系数区 |
| Long Scoreboard(长依赖等待) | 1.178% | 29.016% | 长依赖等待在全部 PC 样本中的占比上升 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 82.598% | 整核 HMMA 利用率下降 |

整步节时 -17.592%. B 从行主序 [K,N] 改成预排 [N,K], 读取同一 K8 的相邻列相隔 16 KiB. B 从转置片段加载转为普通 x2, 写回从直接存储改为经过共享内存和单位通道缩放. 读扇区与长依赖同时增加, 与取数压力上升一致. 多处实现同时变化, 不能把回退归给其中某一项.

**计时范围** 上表两版耗时和吞吐来自本次同卡配对, NCU 复用各自指令编码一致的归档. 下方候选和下一步均使用独立版 cp 批次, 该批本版耗时 7081.6 us. 各步 G 只在本步同批计算.

## 2. 贪心优化

列出 1 个可由本轮直接配对的单项. 耗时与加速比口径同上.

### A. 按 8 个 K 元素预排 B

**观察** 全局读 402.67 百万扇区, 绕过 L1 的 LDGSTS 为 16.779 百万条. 一个 warp 满载 32 个 16 B 向量时理想连续读取只需 16 个扇区.

**分析** 相邻 lane 读不同列却处在相同 K 分组. 按 N 行 K 列预排使这些向量相距过远, 有效载荷可能只占扇区的一半.

**策略** 在 [pack_b](../../../packed.hpp#L15) 中按 [K/8, N, 8] 预排 B (计时外), 同步调整 [B 取址](../../src/intermediate/mma_prepacked.cu#L102) (计时内). 需额外准备权重, 也要检查 L2 复用是否降低.

基线 `mma_prepacked` / A `18_flat_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Sectors(全局读, 百万扇区) | 402.67 | 268.452 |
| DRAM Read(显存读取量, GB) | 3.598 | 3.604 |
| L2 Sector Hit Rate(二级缓存扇区命中率) | 79.802% | 46.082% |
| Long Scoreboard(长依赖等待) | 29.016% | 19.959% |

### 实测结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |
|---|---|---:|---:|---:|---|
| A | [18_flat_b](../../src/intermediate/18_flat_b.cu) | 6598.3 | 1.074x | +6.900% | 初测通过, 未独立复测 |

**选择** B 预排单项在新实现中已过初测线. 历史路线使用既定三项整步, 不把旧版的筛选结论用于新实现. 分步见 [B 预排](../intermediate/18_flat_b.md).

**历史分支** [consumer_unroll](consumer_unroll.md) 对本版节时 +15.95891%, 加速 1.190x, 仅用于解释原分支.

[计时证据与代码指纹](../mainline/mma_prepacked.md)

## 3. NCU 详细指标

<details>
<summary>展开查看本版 mma_prepacked 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 2048 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 13.128205128205128 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 114 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 67584 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7585792.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1647770101.8443763 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 12499641.256410256 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 12512338.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 12147578.746794872 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 12145301.897435898 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 12000527.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 12505663.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 82.59789544031817 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 34.631114510611525 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 26.872136614290504 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 35.641477778637686 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.52442252485816 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.695630415909223 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.164124503273687 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.508183789137803 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.9220587793567976 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.2210523524848818 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.2282207885033449 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.586779971187086 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1466688145429036 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 14.666881454290358 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1781654.9743589743 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 555876352.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.0866247206944686 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.027473161798988 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.464310654814897 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 10.774697065832193 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 10.469256359724573 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.8198344222472316 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.993025751052574 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.464310654814897 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.767177416586117 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 21.251922559381377 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 20.649473860079542 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 21.234273412757577 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.832964346536285 % |
| `dram__bytes_read.sum`(显存读取总量) | 3598153728.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 9.651766192385871 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 474328023758.0993 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67550208.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.18119815415041476 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 112442304.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2110944.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 79.80182160095049 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 68157440.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 393216.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 402669568.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 402669568.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16779264.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 7.7420722919602065 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.33298905602415757 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.6431156934095634 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 1.1307293396052522 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 14.147782640821996 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.046034768527867705 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.004032070916198979 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.5074630387307979 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.045559580787082506 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.10985641029176184 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.009312953305373026 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.025670366804035075 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 4.2275209005755013e-07 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 462619 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 134234 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 5505 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 28639 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 19825 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 244057 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 827 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 58 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 8789 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1921 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 183 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 458 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 17393 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 721 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
