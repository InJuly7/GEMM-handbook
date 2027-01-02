# FP16 GEMM / 4096x8192x8192 均匀随机输入 / stage_a / CTA 共用 A

**24489.2 us / 耗时为基线的 40.12% / 加速 2.492x** 每块 A 由整个 CTA 合作搬运一次. 重复全局加载减少, 共享读冲突随之出现.

[场景路线](README.md) / [上一版](thread_tile_8x8.md) / [下一版](stage_b.md) / [本版源码](../stage_a.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `thread_tile_8x8` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +59.85099%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.013206 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../stage_a.cu#L17)** 8 个 warp 排成 2x4, 每个覆盖 64x32 个输出. 每 4 个 lane 平分一行的 32 列, 每线程计算相隔 8 行的 8 行, 每行连续 8 列. 线程分两次各搬 8 个 A 元素, CTA 同步后从共享内存取 A, 仍直接读取全局 B.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 8 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 47.112% |
| Pipeline Stages | 1 | 计算路径 | HFMA2 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 61040.4 | 24489.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 9.01 | 22.45 | 79.07 | 28.39% |
| DRAM 读写带宽 (GB/s) | 55.84 | 42.22 | 4814.30 | 0.88% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/stage_a.md)估算, HFMA2 每 SM 每周期 512 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 6952.5 us, 访存 55.8 us, 下界 6952.5 us. 实际 DRAM 读写为最低量的 4.04 倍, 带宽仅占峰值 0.88%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../stage_a.cu#L25)相对基线 [thread_tile_8x8](../thread_tile_8x8.cu) 的差分节选.

```diff
+    extern __shared__ half smem[];
+    half *sa = smem;
+#pragma unroll
+        for (int p = 0; p < 2; ++p) {
+#pragma unroll
+            for (int x = tid; x < 2048; x += 256) {
+                sa[p * 2048 + x] = A[(row + x / 16) * K + k + p * 16 + x % 16];
+            }
+        }
+        __syncthreads();
-                half2 a = __half2half2(A[(row + m + i * 8) * K + k + t]);
+                half2 a = __half2half2(sa[(t / 16) * 2048 + (m + i * 8) * 16 + t % 16]);
+        __syncthreads();
-constexpr int Stages = 0, BM = 128, BN = 128, TileK = 32;
+constexpr int Stages = 1, BM = 128, BN = 128, TileK = 32;
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Instructions(普通全局读, 百万条) | 1610.613 | 603.98 | 全局 A 只按 CTA 搬运一次 |
| Shared Loads(普通共享读, 百万条) | 0 | 1073.742 | A 的多次消费改走共享内存 |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0 | 1077.945 | 共享读引入 bank 冲突 |

两次 CTA 同步分别防止提前读和提前覆盖. 节时 +59.878%, 即使长依赖样本占比上升, 占比也不能直接换算成绝对等待时间.

## 2. 贪心优化

**当前瓶颈** 长依赖仍占 51.699% 的 PC 样本. 每个 K 位置, 不同输出行的线程反复请求同一段 B.

该批次只有 1 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 把 B 也暂存到共享内存

**观察** 普通全局读为 603.98 百万条, 长依赖占 PC 样本的 51.699%, 高于短依赖的 10.246%.

**分析** 两个 M 向 warp 和同一 warp 中不同行的线程共享 B 的列范围. 当前 B 的复用依靠缓存, 每个读者都要发出请求.

**策略** 在[本版计算循环](../stage_a.cu#L44)用现有同步点一起发布 B 的 32x128 分块, 让多个线程复用. 需要再占 8 KiB 共享内存, 并可能增加共享访问等待.

基线 `stage_a` / A `stage_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 603.98 | 134.218 |
| DRAM Read(显存读取量, GB) | 1.02 | 3.511 |
| Long Scoreboard(长依赖等待) | 51.699% | 18.326% |
| Shared Loads(普通共享读, 百万条) | 1073.742 | 1207.96 |
| Achieved Occupancy(实测活跃 warp 占比) | 47.112% | 36.336% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | stage_a | 24489.2 | 1.000x | - | 本版 |
| A | [stage_b](../stage_b.cu) | 22314.3 | 1.098x | +8.892% | 复测通过 |

**选择** A 显著减少全局加载, 虽然 DRAM 读取量增加, 整核依然提速. 原始顺序下一版为 `stage_b`. `stage_b` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 stage_a 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 9216 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 11.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 25672224.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1819998774.9705374 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 46723416.23076923 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 46804839.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 46413690.10897436 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 46205583.71794872 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 39932244.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 46753338.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 67.50438607971628 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 79.95160994970121 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 79.95160994970121 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 80.84763895210544 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 47.111918536982344 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.1516278636687 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.098371460283577 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 27.639356961611306 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.512143390995526 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 1.205596764731187 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 1.260578847806094 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.1478148479851416 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.5345464989538687 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 53.45464989538687 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 24810259.692307692 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 7740801024.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 32.704032748533976 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 32.341576129910585 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 13.28368347134469 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 48.777832997667474 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 48.23723152053302 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 6.754607161156372 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.5246101444510454 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 13.28368347134469 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 63.92322330962147 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 0.0006819022674840278 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 0.0006743447900314968 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 0.0006934424452179357 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 0.8590902789625479 % |
| `dram__bytes_read.sum`(显存读取总量) | 1019602688.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 0.8081553581032022 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 39716180725.12923 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 64261632.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.05093492085934575 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 31862584.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2008176.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 79.85222060104896 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 80.23688591363215 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 79.96302098035812 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 72.02207394417611 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 603979776.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 1140850688.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 1073741824.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 67108864.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 1207959552.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 965920950.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 242038602.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 8368962.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 603979776.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 8.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 7.222442263018655 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 1.4469569756062604 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.2870423621309184 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.38414370735502523 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 1.1088118349751603 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.10358918139797031 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.008942652645008061 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.2530985354867126 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.04274276247160791 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.18256880886976454 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0017669474017918195 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.02447542474069391 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 1.1458755111656996e-07 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 1761411 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 910627 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 180473 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 160947 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 48175 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 136287 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 13691 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 1272 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 153758 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 22347 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 295 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 3009 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 125187 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 5341 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/stage_a.md)
