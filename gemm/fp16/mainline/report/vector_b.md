# FP16 GEMM / 4096x8192x8192 均匀随机输入 / vector_b / B 向量搬运

**19740.6 us / 耗时为基线的 94.50% / 加速 1.058x** A 和 B 均以 16 B 为单位加载. 拷贝指令减少后, 主要工作转到共享读取与 half2 乘加.

[场景路线](README.md) / [上一版](vector_a.md) / [下一版](mma.md) / [本版源码](../vector_b.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `vector_a` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +5.52664%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.013206 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../vector_b.cu#L17)** 8 个 warp 排成 2x4, 每个覆盖 64x32 个输出. 每 4 个 lane 平分一行的 32 列, 每线程计算相隔 8 行的 8 行, 每行连续 8 列. 每个 K16 面板由两个线程复制 A 的一行, 16 个线程复制 B 的一行. 每线程对 A 和 B 各搬 16 B.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 60 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 48.079% |
| Pipeline Stages | 1 | 计算路径 | HFMA2 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 20890.4 | 19740.6 | - | - |
| 有效计算吞吐 (TFLOP/s) | 26.32 | 27.85 | 79.07 | 35.22% |
| DRAM 读写带宽 (GB/s) | 141.05 | 168.25 | 4814.30 | 3.49% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/vector_b.md)估算, HFMA2 每 SM 每周期 512 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 6952.5 us, 访存 55.8 us, 下界 6952.5 us. 实际 DRAM 读写为最低量的 13.40 倍, 带宽仅占峰值 3.49%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../vector_b.cu#L41)相对基线 [vector_a](../vector_a.cu) 的差分节选.

```diff
@@ B 的线程起点 @@
- vector_a.cu#L51  const int ld_gmem_B_r = k + p * 16 + x / 128;
- vector_a.cu#L52  const int ld_gmem_B_c = x % 128;
+ vector_b.cu#L47  const int ld_gmem_B_r = k + p * 16 + tid / (128 / elems);
+ vector_b.cu#L48  const int ld_gmem_B_c = tid % (128 / elems) * elems;
@@ 搬运宽度 @@
- vector_a.cu#L55  sb[p * 2048 + (st_smem_B_r * LDB + st_smem_B_c)] = B[ld_gmem_B_r * N + col + ld_gmem_B_c];
+ vector_b.cu#L52  *reinterpret_cast<int4 *>(st_smem_B) = *reinterpret_cast<const int4 *>(ld_gmem_B);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Instructions(普通全局读, 百万条) | 75.497 | 16.777 | 每线程每片只需一次 B 向量读 |
| Shared Stores(普通共享写, 百万条) | 75.497 | 16.777 | 对应的共享写也合并 |
| DRAM Read(显存读取量, GB) | 3.116 | 3.529 | 实际 DRAM 字节未随指令减少 |

同一行的每组 8 个连续 half 以 int4 读写, 要求起点按 16 B 对齐. 两序平均节时 +5.503%.

## 2. 贪心优化

**当前瓶颈** 全局读已经降至 16.777 百万条, 普通共享读却有 1207.96 百万条. SIMT 路径仍需按每对元素组织乘加.

该批次只有 2 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 用 warp 级 MMA 计算

**观察** HMMA FP16 的持续峰值占比为 0%, 动态 warp 指令有 6511.903 百万条, 其中普通共享读占 1207.96 百万条.

**分析** half2 每条线程指令只处理两对元素. 固定的整块形状可让整个 warp 协作处理一个 16x8x16 矩阵乘加.

**策略** 在[本版计算循环](../vector_b.cu#L73)换用 m16n8k16, 让每个 lane 按指令约定装配片段并写回对应元素. 片段映射与 MMA 不可拆开, 寄存器压力可能导致溢出.

基线 `vector_b` / A `mma`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| HMMA FP16(稠密路径持续峰值, elapsed) | 0% | 63.584% |
| Warp Instructions(动态 warp 指令, 百万条) | 6511.903 | 652.771 |
| Shared Loads(普通共享读, 百万条) | 1207.96 | 268.435 |
| Local Sectors(局部内存读写扇区) | 0 | 185477988 |
| Barrier(屏障等待) | 5.373% | 15.257% |

### B. 仅重排 SIMT 的列归属

**观察** 全局写请求对应 8.374 百万扇区. 写完 64 MiB 的 C 按 32 B 一扇区算, 理想连续覆盖只需约 2.097 百万扇区.

**分析** 四个相邻 lane 在同一次写中相隔 8 列. 缩短间距可能提高单条指令覆盖的扇区利用率.

**策略** 在[本版计算循环](../vector_b.cu#L62)把相邻 lane 的列间距改成 2, 同步调整 B 读取和 C 写回的列号. 代价是原来的连续共享读可能被拆开.

基线 `vector_b` / B `q01_lanes`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Store Sectors(全局写, 百万扇区) | 8.374 | 4.192 |
| Shared Loads(普通共享读, 百万条) | 1207.96 | 1610.613 |
| Shared Store Bank Conflicts(共享内存写冲突, 百万次) | 0.544 | 0.977 |
| Registers per Thread(寄存器/线程) | 60 | 61 |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | vector_b | 19740.6 | 1.000x | - | 本版 |
| A | [mma](../mma.cu) | 8990.9 | 2.196x | +54.455% | 复测通过 |
| B | [q01_lanes](../../experiments/src/controls/q01_lanes.cu) | 19772.8 | 0.998x | -0.162% | 有回退 |

**选择** A 大幅压缩动态指令, 即使出现局部内存访问仍最快. B 的写扇区数接近减半, 但共享读指令增加, 两组输入均回退. 原始顺序下一版为 `mma`. `mma` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 vector_b 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 6.564102564102564 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 60 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17408 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 21379296.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1827819314.2489889 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 39077490.15384615 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 39139918.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 37933055.477564104 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 37930635.65384615 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 37486876.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 39024700.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 70.52758124147852 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 96.00164736060825 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 96.00164736060825 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 98.90431216927887 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 48.07904124561642 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.77058639719451 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.686043570907852 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.43118403113176 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.69259171500848 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 1.5725817204341224 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 1.6286079046951354 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.201015903597884 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.5502192763163515 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 55.02192763163515 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 20871483.076923076 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 6511902720.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 36.329042422866564 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 35.26284995197537 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 6.543433575351322 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 41.98186351958224 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 40.749770851750554 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.8576015464579574 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 8.010943644298598 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 6.543433575351322 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 72.62236620443232 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 0.0008306660767626087 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 0.0008062875119064218 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 0.0008291218262084591 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 3.423540420002065 % |
| `dram__bytes_read.sum`(显存读取总量) | 3529239808.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 3.3590388303633776 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 165077456619.71283 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67769856.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.064501589638687 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 110288744.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2117808.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 2.2611343499385947 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 48.83274500478514 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.006154924631118774 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 74.47279004578121 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 16777216.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 1224736768.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 1207959552.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 16777216.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 16522.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268418934.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 8374178.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 8.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.2878741873648365 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 2.8804240329901 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9276954733392496 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.745022083299009 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 1.2020709735267923 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 3.9594254436489633 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.00231087481605313 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.858070345004349 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.015517668257780592 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.08478003268559953 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0020900186376726594 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.014773362228420359 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 1.348299254399112e-07 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 1444827 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 138155 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 301034 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 99590 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 77635 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 122513 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 396772 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 321 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 189064 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 8701 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 269 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 1626 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 107471 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 1673 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/vector_b.md)
