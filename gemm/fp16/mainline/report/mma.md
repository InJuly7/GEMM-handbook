# FP16 GEMM / 4096x8192x8192 均匀随机输入 / mma / warp 级 MMA

**8990.9 us / 耗时为基线的 45.54% / 加速 2.196x** 将逐对乘加换成 Tensor Core 矩阵乘加, 指令数锐减. A 和 B 片段仍由线程手动组装.

[场景路线](README.md) / [上一版](vector_b.md) / [下一版](ldmatrix_a.md) / [本版源码](../mma.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `vector_b` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +54.82809%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../mma.cu#L24)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程按 16 B 向量搬运 A 和 B, 在共享内存中交换数据.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 47.936% |
| Pipeline Stages | 1 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 19740.6 | 8990.9 | - | - |
| 有效计算吞吐 (TFLOP/s) | 27.85 | 61.15 | 105.43 | 58.00% |
| DRAM 读写带宽 (GB/s) | 168.25 | 373.57 | 4814.30 | 7.76% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/mma.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.59 倍, 带宽仅占峰值 7.76%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../mma.cu#L96)相对基线 [vector_b](../vector_b.cu) 的差分节选.

```diff
-    half2 acc[rows][cols / pair] = {};
+    uint32_t acc[4][4][2] = {};
+                    ra[st_reg_A_r][st_reg_A_c] = *reinterpret_cast<const uint32_t *>(ap + ld_smem_A_r * 16 + ld_smem_A_c);
+                    rb[st_reg_B_c][st_reg_B_r] = __half_as_ushort(bp[ld_smem_B_r * LDB + ld_smem_B_c])
+                                               | (uint32_t(__half_as_ushort(bp[(ld_smem_B_r + 1) * LDB + ld_smem_B_c])) << 16);
-                    acc[st_reg_C_r][st_reg_C_c] = __hfma2(a, b[ld_reg_B_c], acc[st_reg_C_r][st_reg_C_c]);
+                    HMMA16816(acc[st_reg_C_r][st_reg_C_c][0], acc[st_reg_C_r][st_reg_C_c][1],
+                              ra[ld_reg_A_r][0], ra[ld_reg_A_r][1], ra[ld_reg_A_r][2], ra[ld_reg_A_r][3],
+                              rb[ld_reg_B_c][0], rb[ld_reg_B_c][1],
+                              acc[st_reg_C_r][st_reg_C_c][0], acc[st_reg_C_r][st_reg_C_c][1]);
-            *reinterpret_cast<half2 *>(C + st_gmem_C_r * N + col + st_gmem_C_c) = acc[ld_reg_C_r][ld_reg_C_c];
+            const int st_gmem_C = st_gmem_C_r * N + col + wn + ld_reg_C_c * 8 + st_gmem_C_c;
+            *reinterpret_cast<uint32_t *>(C + st_gmem_C) = acc[ld_reg_C_r][ld_reg_C_c][0];
+            *reinterpret_cast<uint32_t *>(C + st_gmem_C + 8 * N) = acc[ld_reg_C_r][ld_reg_C_c][1];
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| HMMA FP16(稠密路径持续峰值, elapsed) | 0% | 63.584% | 转到稠密 Tensor Core 路径 |
| Warp Instructions(动态 warp 指令, 百万条) | 6511.903 | 652.771 | 每次矩阵操作覆盖更多乘加 |
| Local Sectors(局部内存读写扇区) | 0 | 185477988 | 片段和累加值并存, 出现寄存器溢出 |

片段布局随指令一起改变, 无法单独归因给写回重排. 编译日志记录 56 B 溢出写和 52 B 溢出读, 整体仍节时 +54.455%.

## 2. 贪心优化

**当前瓶颈** 每个调度器每活跃周期只有 0.398 个可发射 warp. MMA 前手动装配片段, 还产生了 185477988 个局部内存读写扇区.

该批次只有 1 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 用 ldmatrix.x4 装载 A

**观察** 普通共享读有 268.435 百万条, 读冲突有 537.878 百万次, HMMA 稠密路径仅达到持续峰值的 63.584%.

**分析** 为组成 A 的 16x16 片段, 每个 lane 要计算四个地址并加载四份数据. warp 级片段加载可以直接得到指令需要的分布.

**策略** 在[本版计算循环](../mma.cu#L71)让各 lane 提供行地址, 用 ldmatrix.x4 取代手动组装 A, B 保持原样. 共享内存布局不变, 因此冲突与短依赖可能仍在.

基线 `mma` / A `ldmatrix_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 268.435 | 134.218 |
| Local Sectors(局部内存读写扇区) | 185477988 | 16952824 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 63.584% | 68.069% |
| Short Scoreboard(短依赖等待) | 3.366% | 22.370% |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 537.878 | 536.911 |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | mma | 8990.9 | 1.000x | - | 本版 |
| A | [ldmatrix_a](../ldmatrix_a.cu) | 8437.9 | 1.066x | +6.151% | 复测通过 |

**选择** A 将普通共享读指令减半, 局部内存访问也减少. 短依赖占比上升, 仍需继续检查共享读取. 原始顺序下一版为 `ldmatrix_a`. `ldmatrix_a` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 mma 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17408 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 9764448.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1662914026.3189008 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 16237437.538461538 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 16272571.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 15733268.89423077 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 15738584.41025641 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 15559329.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 16186071.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 63.58417447906521 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 87.42031851861735 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 87.42031851861735 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 90.19120935764869 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 47.93573597835727 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.678871026148652 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.601753819478166 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.321052488622474 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.672179236099156 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.3977811769456002 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.412761648177342 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5317417984576438 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.13298145607728457 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 13.298145607728456 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 2092215.7948717948 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 652771328.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 0.355677900931083 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.34475062049704747 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.501996797705027 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 28.081871345181682 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 27.2191287274986 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.3831109027900845 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.00266925253982051 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.501996797705027 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 0.3583471534709035 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 16.399887604657216 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 15.896043619766303 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 16.346224542591713 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 7.601470966945634 % |
| `dram__bytes_read.sum`(显存读取总量) | 3566254336.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 7.431784884704028 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 365228463093.8687 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 81426432.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.1696860822416061 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 111445448.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2544576.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 21.736822169226127 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 61.45088498633539 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.005844235420227052 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 80.33968315329054 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 16777216.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 33619968.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 4358144.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 285212672.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 268435456.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 16777216.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 15688.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268419768.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4190670.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 7.071706406100911 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 1.8753827376969268 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.33839148161505 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 8.852658712704233 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 12.125441818390398 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 22.211246085257777 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.15943332278689887 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.9913544922524178 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.019486763297423954 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.01715398854509969 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.015428531733527043 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.002329585300239991 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 1.2255339420832082e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 599504 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 75534 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 20177 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 25194 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 91468 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 126621 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 227022 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 1706 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 20246 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 196 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 228 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 16 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 10895 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 197 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/mma.md)
