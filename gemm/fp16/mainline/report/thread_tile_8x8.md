# FP16 GEMM / 4096x8192x8192 均匀随机输入 / thread_tile_8x8 / 每线程 8x8

**61040.4 us / 耗时为基线的 95.19% / 加速 1.051x** 一次读取的 B 供 8 行复用, 换来更大的寄存器开销.

[场景路线](README.md) / [上一版](thread_tile_4x8.md) / [下一版](stage_a.md) / [本版源码](../thread_tile_8x8.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `thread_tile_4x8` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +4.82574%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.013206 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../thread_tile_8x8.cu#L10)** 8 个 warp 排成 2x4, 每个覆盖 64x32 个输出. 每 4 个 lane 平分一行的 32 列, 每线程计算相隔 8 行的 8 行, 每行连续 8 列. 每步沿 K 读 8 个 A 标量和 4 个 B 的 half2, 更新 32 个 half2 累加器.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 123 |
| CTA Tile | 128x128x32 | SMEM/CTA | 0 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 24.547% |
| Pipeline Stages | 0 | 计算路径 | HFMA2 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 64126.1 | 61040.4 | - | - |
| 有效计算吞吐 (TFLOP/s) | 8.57 | 9.01 | 79.07 | 11.39% |
| DRAM 读写带宽 (GB/s) | 100.04 | 55.84 | 4814.30 | 1.16% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/thread_tile_8x8.md)估算, HFMA2 每 SM 每周期 512 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 6952.5 us, 访存 55.8 us, 下界 6952.5 us. 实际 DRAM 读写为最低量的 13.74 倍, 带宽仅占峰值 1.16%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../thread_tile_8x8.cu#L16)相对基线 [thread_tile_4x8](../thread_tile_4x8.cu) 的差分节选.

```diff
-    const int row = blockIdx.y * 64, col = blockIdx.x * 128;
-    const int wm = (warp % 2) * 32, wn = (warp / 2) * 32;
+    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
+    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
-    half2 acc[4][4] = {};
+    half2 acc[8][4] = {};
-            for (int i = 0; i < 4; ++i) {
+            for (int i = 0; i < 8; ++i) {
-    for (int i = 0; i < 4; ++i) {
+    for (int i = 0; i < 8; ++i) {
-constexpr int Stages = 0, BM = 64, BN = 128, TileK = 32;
+constexpr int Stages = 0, BM = 128, BN = 128, TileK = 32;
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Instructions(普通全局读, 百万条) | 2147.484 | 1610.613 | CTA 数减半, B 的加载次数随之减少 |
| Registers per Thread(寄存器/线程) | 47 | 123 | 每个线程的输出累加器翻倍 |
| Achieved Occupancy(实测活跃 warp 占比) | 60.972% | 24.547% | 寄存器压力增大, 可驻留 warp 减少 |

M 方向的 CTA 高度从 64 扩至 128, 同一 B 元素复用次数翻倍. 虽然驻留率降低, 整核仍节时 +4.812%.

## 2. 贪心优化

**当前瓶颈** 同时沿 N 切分的 4 个 warp 都要读相同的 A, 且单个调度器每活跃周期仅 0.299 个可发射 warp.

该批次只有 1 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 跨 warp 复用 A

**观察** 全局读为 1610.613 百万条, 共 9663.676 百万扇区. L1 命中率达 97.16%, 但普通共享读为 0.

**分析** 同一行的 A 被多个 lane 和 warp 请求. 即使命中缓存, 重复的加载指令和地址计算仍需发射.

**策略** 在[本版计算循环](../thread_tile_8x8.cu#L28)由 CTA 协作把 128x32 的 A 分两片暂存到共享内存, 供各 warp 读取. 代价是同步和潜在的 bank 冲突.

基线 `thread_tile_8x8` / A `stage_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 1610.613 | 603.98 |
| Global Load Sectors(全局读, 百万扇区) | 9663.676 | 1207.96 |
| Shared Loads(普通共享读, 百万条) | 0 | 1073.742 |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0 | 1077.945 |
| Barrier(屏障等待) | 0.000% | 2.735% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | thread_tile_8x8 | 61040.4 | 1.000x | - | 本版 |
| A | [stage_a](../stage_a.cu) | 24489.2 | 2.492x | +59.878% | 复测通过 |

**选择** A 让全局读扇区数下降约 87.5%. 即使引入共享读冲突和屏障, 减少重复全局访问仍带来净收益. 原始顺序下一版为 `stage_a`. `stage_a` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 thread_tile_8x8 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 13.128205128205128 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 123 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 1024 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 66057472.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1828870916.8981729 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 120810589.38461539 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 120894097.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 117430274.2724359 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 117435594.14102565 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 116179197.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 120788329.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 27.508655312972685 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 96.9042525153614 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 96.9042525153614 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 99.68919513616696 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.54745731855325 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.71037268387408 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.170102786039475 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.536516090759951 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.9277977629215557 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.2987071204104023 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.3104565089869457 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.7429089998906343 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.18573578236548713 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 18.573578236548713 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 21810989.948717948 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 6805028864.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 13.038907386619217 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 12.67464916525298 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 1.951239275160211 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 17.589235295692074 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 17.097857960611368 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.3677886791241028 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.0002682976361481636 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 1.951239275160211 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 25.871717472403954 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 8.943254538272118e-05 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 8.693413512889914e-05 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 8.93961370026668e-05 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 1.136215154218494 % |
| `dram__bytes_read.sum`(显存读取总量) | 3618103552.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 1.1145149747569745 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 54772055945.46519 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 70446336.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.021700179461519552 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 113065736.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2201448.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 97.16389837827458 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 48.08934599016918 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 97.17455160700612 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 82.9260494853511 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 1610612736.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 9663676416.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 9390634226.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 273042190.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 8388826.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 1610612736.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 8.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 4.280042535475029 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.005998218342859913 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.4155309591299003 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.10856473137392064 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.0011055860819850936 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 13.672346072164045 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.6078095635673229 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.014829965401347374 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.02421021338363768 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0012382813933325574 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.014401427595326269 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 4.849351796094674e-09 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 3262200 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 649971 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 929 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 215072 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 16765 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 179 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 2124159 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 94725 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 3654 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 220 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 2140 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 152099 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 2284 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/thread_tile_8x8.md)
