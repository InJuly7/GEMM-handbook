# FP16 GEMM / 4096x8192x8192 均匀随机输入 / grid_312 / 312 个常驻 CTA

**4009.8 us / 耗时为基线的 95.98% / 加速 1.042x** 用固定网格轮流处理输出块, 缩小 SM 间工作量差异.

[场景路线](README.md) / [上一版](wgmma_panel.md) / [下一版](stream_64.md) / [本版源码](../grid_312.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**配对** schedule 节时 +4.02483%, 换输入重编译后 order 节时 +4.31892%. 两轮主测与保护组均通过. 上一版时间取本次配对批, 可能与其自身页面不同.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../grid_312.cu#L40)** 256 线程按 16 B 搬运 A/B, cp.async 提交后等待并在 CTA 内同步. 两个 warpgroup 沿 M 各算 64 行, 每个 K32 发两条 K16 WGMMA SS. 等待组完成后复用共享槽. 每 warp 写 16 行, 每线程持有 32 对 FP16. 每 CTA 按网格步长处理 6 或 7 个完整块.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 312x1x1 / 256x1x1 | 寄存器/线程 | 62 |
| CTA Tile | 128x128x32 | SMEM/CTA | 32 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 16x128 输出片段 | 实测 Occupancy | 48.288% |
| [单条 WGMMA](../grid_312.cu#L20) | 64x128x16 | Warpgroup Tile | 64x128x32 |
| Pipeline Stages | 2 | 计算路径 | HGMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 4178.0 | 4009.8 | - | - |
| 有效计算吞吐 (TFLOP/s) | 131.58 | 137.10 | 158.15 | 86.69% |
| DRAM 读写带宽 (GB/s) | 260.64 | 263.08 | 4814.30 | 5.46% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/grid_312.md)估算, HGMMA FP16 每 SM 每周期 1024 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 3476.2 us, 访存 55.8 us, 下界 3476.2 us. 实际 DRAM 读写为最低量的 4.44 倍, 带宽仅占峰值 5.46%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../grid_312.cu#L43)相对基线 [wgmma_panel](../wgmma_panel.cu) 的差分节选.

```diff
@@ 领取输出块 @@
- wgmma_panel.cu#L41  const int row = blockIdx.y * 128, col = blockIdx.x * 128;
+ grid_312.cu#L43  for (int tile = blockIdx.x; tile < (M / 128) * (N / 128); tile += gridDim.x) {
+ grid_312.cu#L44  const int row = tile / (N / 128) * 128, col = tile % (N / 128) * 128;
@@ 启动配置 @@
- benchmark.hpp#L116  dim3 grid(Stripe / BN, M / BM, N / Stripe);
+ grid_312.cu#L120  #define FP16_RESIDENT 312
+ benchmark.hpp#L114  dim3 grid(FP16_RESIDENT);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| SM Active Cycle Spread(各 SM 活跃周期极差) | 14.282% | 3.814% | 同一 CTA 继续领取输出块 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 91.556% | 95.766% | 整核管线利用率上升 |
| Registers per Thread(寄存器/线程) | 58 | 62 | 额外保留块索引 |
| Warp Instructions(动态 warp 指令, 百万条) | 185.336 | 191.569 | 循环和同步增加指令 |

单改调度节时 +4.025%. 2048 个块无法等分给 312 个 CTA, 尾轮仍有 176 块.

## 2. 贪心优化

以下用本轮同卡实测和新采 NCU. 耗时取正逆两序共 14 批合并中位数, G 和加速比按两序配对. 不同批次不混算. 横线表示未独立复测. 等待占比以全部 PC 样本为分母.

**当前瓶颈** SM 活跃周期极差降至 3.814%, 最后一轮只有 176 个输出块. 检查尾波及驻留限制.

### A. 只拆尾波

**观察** SM 极差 3.814%, HGMMA 为 95.766%.

**分析** 尾轮只剩 176 块, 切分可均衡工作量, 但部分和及归约增加寄存器和全局流量.

**策略** 对照[本版代码](../grid_312.cu#L43), 按 145 个 K32 分段, 末到 CTA 归约. 保留原寄存器约束.

基线 `grid_312`, 优化版 `panel_stream`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Registers per Thread(寄存器/线程) | 62 | 76 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.288% | 30.879% |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.814% | 40.214% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 95.766% | 77.728% |
| Long Scoreboard(长依赖等待) | 1.623% | 9.360% |

### B. 只限制寄存器

**观察** 每线程 62 个寄存器, 驻留率 48.288%.

**分析** 当前接近四 CTA 的寄存器预算. 编译约束可能改变调度或引起 spill.

**策略** 对照[本版代码](../grid_312.cu#L40), 仅将 launch_bounds 设为 (256, 4), 仍按完整块执行.

基线 `grid_312`, 优化版 `cap_64`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Registers per Thread(寄存器/线程) | 62 | 62 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.288% | 48.29% |
| Local Sectors(局部内存读写扇区) | 0 | 0 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 95.766% | 95.799% |

### 单项结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| A | [panel_stream](../../experiments/report/reselection/patches/panel_stream.patch) | limits | 3997.4 | 4849.2 | -21.313% | 0.8243x | - | 有回退 |
| B | [cap_64](../../experiments/report/reselection/patches/cap_64.patch) | limits | 3997.4 | 3985.4 | +0.020% | 1.0002x | +0.03399% | 未通过两轮 |

**选择** 单独切分尾波降低驻留率, 只加寄存器约束没有实质收益.

## 3. 协同优化

A 与 B 分别测过, 在同一批次直接对本版测组合.

### A+B. 拆尾波并限制寄存器

**观察** 本版每线程 62 个寄存器, SM 极差 3.814%.

**分析** 单拆尾波增至 76 个寄存器, 驻留率降到 30.879%. 需要同时约束资源, 风险是 spill.

**策略** 对照[本版代码](../grid_312.cu#L43), 保持 312 个 CTA, 对尾波分段并指定每 SM 至少四个 CTA 的编译预算.

基线 `grid_312`, 优化版 `stream_64`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Registers per Thread(寄存器/线程) | 62 | 64 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.288% | 49.789% |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.814% | 2.538% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 95.766% | 98.015% |
| Local Sectors(局部内存读写扇区) | 0 | 0 |
| Long Scoreboard(长依赖等待) | 1.623% | 5.385% |

### 组合结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| A+B | [stream_64](../stream_64.cu) | limits | 3997.4 | 3890.2 | +2.635% | 1.0271x | +2.27553% | 进入主线 |

**选择** A+B 两轮通过, 进入 [stream_64](stream_64.md). 撤掉任一项都不能过线. 仅拆尾波的另一批独立复测也回退超过 21%.

[实测明细、反向消融和预排分支](../../experiments/report/reselection/README.md)

[计时证据与代码指纹](../../experiments/report/mainline/grid_312.md)

## 4. NCU 详细指标

<details>
<summary>展开查看本版 grid_312 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 312 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 312 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 62 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 33792 byte/block |
| `launch__thread_count`(启动线程总数) | 79872 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4526688.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1587750186.8802793 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7187249.717948718 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7205947.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6966978.887820513 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6966949.487179487 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6895207.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7168630.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 95.766262205522 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 52.215808529791076 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 52.215808529791076 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 53.86691202782604 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 48.28795458381833 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.904290933643733 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 32.00813475257151 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.510220346961994 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.726424942384564 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.13660180539580924 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.14847181492229158 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.3525228696089371 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.08813387680100257 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 8.813387680100258 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 614002.2564102564 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 191568704.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.878769514804018 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 1.8211823467055026 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 3.363926742318853 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.271592286849746 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.079358361175344 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.018089806659670755 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.566331333696685 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 3.2933635414064715 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 3.363926742318853 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.361164359061905 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.6986160260038 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.9415655513805 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 25.531435138776864 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 5.3532770904251485 % |
| `dram__bytes_read.sum`(显存读取总量) | 1122321152.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 5.04505473432485 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 247934284845.7857 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 68567040.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3082223561002986 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 35072536.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2142720.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 2.611524141751803 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 78.0636159356664 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 1.2812130153179166 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 86.34291781921333 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 8388608.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 3439230.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 264996226.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4196504.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.1967509303599952 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.0037286538142123783 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9139216483785736 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 80.82937159580946 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.13901347859271584 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 2.0274712101773713 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.3480163681973738 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.5436152932840677 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.03272065689935262 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.2539374687004734 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.005915938071279977 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.04651261288056492 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 2.3123936259783173e-06 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 265610 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 4310 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 10 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 2891 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 244008 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 446 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 6211 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 1119 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1702 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 754 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 54 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 135 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 3099 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 89 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
