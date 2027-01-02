# FP16 GEMM / 4096x8192x8192 均匀随机输入 / async_a / 只异步搬运 A

**6617.9 us / 耗时为基线的 97.60% / 加速 1.025x** A 直接进入共享内存, B 仍经寄存器中转. 提交后立即等待, 不跨块重叠.

[场景路线](README.md) / [上一版](pad_b.md) / [下一版](matrix_b_async_a.md) / [本版源码](../async_a.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**分步实测** 以 `pad_b` 为基线, 节时 +2.39900%. [重编译和新输入复测](../../experiments/report/mainline/async_a.md)节时 +2.36240%, 通过. 耗时与 NCU 列取各版归档. 加速比仅用本步同批计时, 不能用展示耗时反推.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../async_a.cu#L29)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程分别搬运两个 16 B 的 A 和 B 向量. A 发 cp.async.ca, B 同步搬运. 每个 K32 提交并等待后做 CTA 同步. A 用 ldmatrix, B 手动组装.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16.5 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 48.06% |
| Pipeline Stages | 1 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6840.2 | 6617.9 | - | - |
| 有效计算吞吐 (TFLOP/s) | 80.37 | 83.07 | 105.43 | 78.79% |
| DRAM 读写带宽 (GB/s) | 488.23 | 483.19 | 4814.30 | 10.04% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/async_a.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.04 倍, 带宽仅占峰值 10.04%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../async_a.cu#L58)相对基线 [pad_b](../pad_b.cu) 的差分节选.

```diff
@@ -10,0 +11,3 @@
+#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
+#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
+#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
@@ -55 +58 @@
-            *reinterpret_cast<int4 *>(st_smem_A) = *reinterpret_cast<const int4 *>(ld_gmem_A);
+            CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_A)), ld_gmem_A, 16);
@@ -57,0 +61,2 @@
+        CP_ASYNC_COMMIT_GROUP();
+        CP_ASYNC_WAIT_GROUP(0);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Instructions(普通全局读, 百万条) | 16.777 | 8.389 | 只剩 B 的普通全局读 |
| LDGSTS via L1(经 L1, 百万条) | 0 | 8.389 | A 改用异步拷贝 |
| Barrier(屏障等待) | 14.925% | 15.218% | 等待仍在当前块内 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 84.18% | 86.377% | 矩阵管线利用率上升 |

仅替换 A 的搬运链路就节时 +2.399%. 不能把节时归给跨块预取.

## 2. 贪心优化

本轮有 3 个单项. 基线为 `async_a`. 时间取 followup 两序合并中位数, 加速比按配对 G 换算. 下表的 NCU 数值均取[本轮补采](../../experiments/report/steps/README.md), PC 占比以全部 PC 样本为分母.

### A. 置换 A 的共享地址

**观察** 共享读冲突 134.261 百万次, 短依赖占 6.743%.

**分析** A 的共享行距可能造成 bank 竞争. 列置换可分散相邻行的起始 bank.

**策略** 在 A 写入与矩阵加载时使用相同的 XOR 映射, 保持 16 B 对齐, 检查地址计算和寄存器代价.

基线 `async_a` / A `xa`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 134.261 | 0.039 |
| Short Scoreboard(短依赖等待) | 6.743% | 5.819% |
| Registers per Thread(寄存器/线程) | 64 | 72 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.06% | 36.405% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 86.377% | 83.226% |

### B. B 转置矩阵加载

**观察** 普通共享读 134.218 百万条, 每线程 64 个寄存器.

**分析** B 片段由多次标量读拼装. 一次转置矩阵加载可直接交付两个寄存器.

**策略** 将 B 片段改由 ldmatrix.trans 加载, 观察指令减少能否抵消驻留率损失.

基线 `async_a` / B `matrix_b_async_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 134.218 | 0 |
| Warp Instructions(动态 warp 指令, 百万条) | 518.472 | 320.356 |
| Registers per Thread(寄存器/线程) | 64 | 75 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.06% | 36.329% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 86.377% | 87.122% |

### C. 只改变 B 的搬运

**观察** 普通全局读 8.389 百万条, 长依赖占 20.381%.

**分析** B 仍由寄存器转入共享内存. 让硬件直接拷贝可缩短依赖链.

**策略** 仅将 B 的两个 16 B 向量改为 cp.async.ca, 每 K32 提交并等待一组, 检查同步开销.

基线 `async_a` / C `ab`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 8.389 | 0 |
| LDGSTS via L1(经 L1, 百万条) | 8.389 | 16.777 |
| Long Scoreboard(长依赖等待) | 20.381% | 18.001% |
| Barrier(屏障等待) | 15.218% | 18.176% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 86.377% | 82.536% |

### 单项结果

| 单项 | 实现 | 耗时 (us) | 相对本版加速比 | 节时 | 判定 |
|---|---|---:|---:|---:|---|
| A | [xa](../../experiments/report/steps/xa.patch) | 6858.2 | 0.964x | -3.693% | 有回退 |
| B | [matrix_b_async_a](../matrix_b_async_a.cu) | 6522.6 | 1.014x | +1.374% | 主测提速 |
| C | [ab](../../experiments/report/steps/ab.patch) | 6899.0 | 0.959x | -4.303% | 有回退 |

**选择** 仅 `matrix_b_async_a` 通过主测和保护组.

**保留路线** 下一步为 [matrix_b_async_a](matrix_b_async_a.md), 以本版为基线节时 +1.37384%, 加速 1.014x. [新输入复测](../../experiments/report/mainline/matrix_b_async_a.md)节时 +1.37301%, 通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 async_a 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17920 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 7245088.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1649767708.9317935 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 11952712.23076923 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 11987957.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 11574430.983974358 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 11572405.32051282 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 11426970.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 11917612.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 86.37738796059156 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 70.19158565528193 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 70.19158565528193 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 72.49830965320837 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 48.05989014744142 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.758329694362512 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.700042803525275 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.37947533490132 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.6884922484616345 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.3340574930024105 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.34517411746042953 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5743899074058929 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.14357431721195593 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 14.357431721195594 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1661768.2051282052 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 518471680.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 0.4819103189011362 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.46657707730177933 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 6.0960294012409255 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 26.093946307053617 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 25.263698920114425 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.8809860811519457 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.0036302095585772974 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 6.0960294012409255 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 0.4855405284597135 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 22.304007527898914 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 21.59434699014789 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 22.205905645142312 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.832127854358246 % |
| `dram__bytes_read.sum`(显存读取总量) | 3426741504.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 9.624276775886633 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 472974448895.58276 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 74005760.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.2078510784716138 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 107085672.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2312680.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 10.053093719018442 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 53.37531846557753 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.029338523745536804 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 80.15886801225281 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 8388608.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 12599296.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 65536.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 176160768.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 134217728.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 8388608.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 78755.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268356701.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4185487.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 10.651301657849848 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 3.60918204370169 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.273710552871207 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 8.215322175178619 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 23.423884027659373 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 2.8991312798131763 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.09070409629091875 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.3254995999836443 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.02453960123345448 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.01606153424209437 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.02230412892484707 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.0014727063093032927 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 4.050310253765438e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 440882 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 89854 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 29730 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 19110 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 67093 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 190892 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 23372 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 822 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 10841 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 141 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 234 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 11 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 8573 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 205 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/async_a.md)
