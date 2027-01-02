# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / 15_pingpong / 双槽重叠搬运

**6520.1 us / 耗时为基线的 99.57% / 加速 1.004x** 在计算当前槽时写下一槽. 长依赖占比大幅下降, 整核节时仍不足 1%.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](14_slots.md) / [本版源码](../../src/intermediate/15_pingpong.cu) / [原始顺序](README.md)

**归档原因** 与保留基线 [dual_async](../../../mainline/report/dual_async.md) 历史同批节时 -2.693%, 新输入[独立复测](../mainline/validation.md)节时 -2.68578%, 复测未过线. 本页开头和差分保留原始直接基线 `14_slots`, 下方候选只复原当时的实验.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../../src/intermediate/15_pingpong.cu#L30)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. 先等首槽就绪并同步. 稳态先发下一槽, 再从当前槽读片段计算, 等待完成并同步后交换. 最后算完余块.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 76 |
| CTA Tile | 128x128x32 | SMEM/CTA | 33 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 36.447% |
| Pipeline Stages | 2 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6549.6 | 6520.1 | - | - |
| 有效计算吞吐 (TFLOP/s) | 83.94 | 84.32 | 105.43 | 79.97% |
| DRAM 读写带宽 (GB/s) | 524.95 | 523.34 | 4814.30 | 10.87% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/15_pingpong.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.76 倍, 带宽仅占峰值 10.87%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/15_pingpong.cu#L91)相对基线 [14_slots](../../src/intermediate/14_slots.cu) 的差分节选.

```diff
@@ -55 +54,0 @@
-        CP_ASYNC_WAIT_GROUP(0);
@@ -84,4 +83,10 @@
-    for (int k = 0; k < K; k += 32) {
-        load_tile(k, (k / 32) % 2);
-        __syncthreads();
-        compute_tile((k / 32) % 2);
+    for (int i = 0; i < STAGES - 1; ++i) load_tile(i * 32, i);
+    CP_ASYNC_WAIT_GROUP(0);
+    __syncthreads();
+    for (int i = STAGES - 1; i < tiles; ++i) {
+        load_tile(i * 32, i % STAGES);
+        compute_tile((i + 1) % STAGES);
+        CP_ASYNC_WAIT_GROUP(0);
@@ -89,0 +95,2 @@
+    for (int i = 0; i < STAGES - 1; ++i) compute_tile((tiles - STAGES + 1 + i) % STAGES);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Long Scoreboard(长依赖等待) | 19.188% | 0.952% | 计算与下一次全局搬运重叠 |
| Short Scoreboard(短依赖等待) | 5.775% | 12.283% | 片段读取与使用仍紧邻 |
| Barrier(屏障等待) | 5.849% | 18.925% | 换槽同步的样本占比增加 |

等待点从发出搬运后移至计算结束, 需要双槽隔离读写. 节时 +0.430%, 未达到当前主测门槛.

**计时批次** 耗时列用各版归档的两序合并中位数. 本页计时和 G 均来自 finalL (extra), 14 和 15 及两个候选各自以同一批日志核对. G 和加速比只用同批配对, 不从耗时列反推.

## 2. 贪心优化

**当前瓶颈** 长依赖只占 0.952%, 短依赖升至 12.283%. 从共享内存取首个 K16 片段后很快就要使用, 值得尝试提前读取.

该批次只有 2 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 提前取 A 首片

**观察** 短依赖占 12.283%, 长依赖仅 0.952%, HMMA 为稠密持续峰值的 87.994%.

**分析** 每个 K32 的首个 A 片段要等 ldmatrix.x4 完成. 提前加载可让后续搬运发射与片段等待重叠.

**策略** 在[本版计算循环](../../src/intermediate/15_pingpong.cu#L67)换槽同步后先读 A 的首个 K16 片段, 再发下一槽的搬运. 代价是延长寄存器生存期.

基线 `15_pingpong` / A `next_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 12.283% | 3.685% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 87.994% | 95.416% |
| Registers per Thread(寄存器/线程) | 76 | 82 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.447% | 24.629% |

### B. 只提前取 B 首片

**观察** 短依赖占 12.283%, 每调度器平均仅 0.32 个 warp 可发射. 当前 B 的转置加载也紧邻 MMA.

**分析** B 每片寄存器数比 A 少, 提前加载可能以更低的资源开销换取供数改善.

**策略** 在[本版计算循环](../../src/intermediate/15_pingpong.cu#L72)只把 B 的第一个 K16 片段移到换槽同步后, A 保持原序. 观察寄存器压力与矩阵发射.

基线 `15_pingpong` / B `q12_only_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 12.283% | 10.615% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 87.994% | 92.006% |
| Registers per Thread(寄存器/线程) | 76 | 72 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.447% | 36.244% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | 15_pingpong | 6520.1 | 1.000x | - | 本版 |
| A | [next_a](../../../mainline/next_a.cu) | 6013.9 | 1.084x | +7.774% | 复测通过 |
| B | [q12_only_b](../../src/controls/q12_only_b.cu) | 6242.8 | 1.044x | +4.252% | 待独立复测 |

**选择** 两项计时都过线. A 的短依赖占比下降更多, 即便驻留率降低, 整核仍比只先读 B 更快. 原始顺序下一版为 `next_a`. `next_a` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 15_pingpong 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 8.752136752136751 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 76 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 34816 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7059936.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1661938589.37575 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 11733180.076923076 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 11747428.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 11408795.080128206 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 11408885.461538462 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 11274608.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 11735301.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 87.99354094710282 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 43.073638988505756 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 43.073638988505756 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 44.29799602461449 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 37.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 36.446871029164754 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 23.325997458665444 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 24.005508594444986 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 23.02911576119641 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 5.83185440520737 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.31998580188949 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.33599367620133674 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5351583759840196 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.13379170570824214 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 13.379170570824215 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1526390.1538461538 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 476233728.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.49195603913156 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.4230806004212164 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.698266672413874 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 11.372598783683522 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 11.05827031311552 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.9615139534079704 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 2.128334821748122 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.698266672413874 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.495638279307595 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 22.623683641557896 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 21.998385236775704 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 22.621386381176574 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 10.648993066820045 % |
| `dram__bytes_read.sum`(显存读取总量) | 3627186688.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 10.454354499318345 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 513770477239.45374 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67530752.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.1946385675016988 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 113349584.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2110336.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 1.2370637746957631 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 48.33706356012832 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.017540156841278076 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 79.77770857363835 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 67108864.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 47084.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268388372.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4196923.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.4250859054618869 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 5.315640496260656 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.347902174316934 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 8.348928013375646 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 21.754779550400436 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 2.7362523921679145 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.15004660742025777 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.3918636982013883 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.02659654005554607 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.023646213626801717 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0233780238947682 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.037513163180909886 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 434489 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 4135 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 53368 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 24088 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 82227 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 216632 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 27329 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 1471 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 13705 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 235 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 281 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 359 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 10392 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 261 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../mainline/15_pingpong.md)
