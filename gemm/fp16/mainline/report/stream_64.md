# FP16 GEMM / 4096x8192x8192 均匀随机输入 / stream_64 / 尾波切分与寄存器预算

**3890.2 us / 耗时为基线的 97.37% / 加速 1.027x** 只拆最后 176 块, 以 64 个寄存器维持驻留.

[场景路线](README.md) / [上一版](grid_312.md) / [本版源码](../stream_64.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**配对** limits 节时 +2.63452%, 换输入重编译后 limits2 节时 +2.27553%. 两轮主测与保护组均通过. 上一版时间取本次配对批, 可能与其自身页面不同.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003242 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |
| `partials` | 工作区 | [176, 3, 8192] | uint32 | 每项打包两个 FP16 |
| `counts` | 工作区 | [176] | unsigned | 每块一个到达计数器, 末到者复位 |

**[执行分工](../stream_64.cu#L50)** 256 线程按 16 B 搬运 A/B, cp.async 提交后等待并在 CTA 内同步. 两个 warpgroup 沿 M 各算 64 行, 每个 K32 发两条 K16 WGMMA SS. 等待组完成后复用共享槽. 每 warp 写 16 行, 每线程持有 32 对 FP16. 前六轮每 CTA 独立写回. 尾波按 145 个 K32 为一段分配, 跨块时分别处理. 各片写出 partials, CTA 同步后线程 0 用 GPU 范围 acq_rel 原子计数. 末到 CTA 按片序归约并覆盖写回. 工作区共 17,302,208 B, 分配与初始清零在计时外, 部分和、复位和归约在计时内.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 312x1x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 32 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 16x128 输出片段 | 实测 Occupancy | 49.789% |
| [单条 WGMMA](../stream_64.cu#L20) | 64x128x16 | Warpgroup Tile | 64x128x32 |
| Pipeline Stages | 2 | 计算路径 | HGMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 3997.4 | 3890.2 | - | - |
| 有效计算吞吐 (TFLOP/s) | 137.53 | 141.32 | 158.15 | 89.36% |
| DRAM 读写带宽 (GB/s) | 263.08 | 274.15 | 4814.30 | 5.69% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/stream_64.md)估算, HGMMA FP16 每 SM 每周期 1024 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 下界忽略分片工作区. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 3476.2 us, 访存 55.8 us, 下界 3476.2 us. 实际 DRAM 读写为最低量的 4.36 倍, 带宽仅占峰值 5.69%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../stream_64.cu#L36)相对基线 [grid_312](../grid_312.cu) 的差分节选.

```diff
@@ 驻留约束 @@
- grid_312.cu#L40  __global__ void __launch_bounds__(256) gemm_fp16_grid_312(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K) {
+ stream_64.cu#L50  __global__ void __launch_bounds__(256, 4) gemm_fp16_stream_64(const half *__restrict__ A, const half *__restrict__ B, half *__restrict__ C, int M, int N, int K, uint32_t *partials, unsigned *counts) {
@@ 任务粒度 @@
- grid_312.cu#L43  for (int tile = blockIdx.x; tile < (M / 128) * (N / 128); tile += gridDim.x) {
+ stream_64.cu#L37  constexpr int Tail = 2048 - Full, Step = (Tail * 256 + Grid - 1) / Grid;
+ stream_64.cu#L59  const int count = split ? min(256 - first, end - cursor) : 256;
@@ 末到归约 @@
+ stream_64.cu#L134  ARRIVE_LAST(old, counts + index);
+ stream_64.cu#L146  if (parts == 3) value = __hadd2(value, *reinterpret_cast<half2 *>(dst + 16384 + i * 256));
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Registers per Thread(寄存器/线程) | 62 | 64 | 限制编译器的寄存器预算, 无 spill |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.814% | 2.538% | 减小尾波的负载差异 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 95.766% | 98.015% | 整次 launch 的管线利用率 |
| Long Scoreboard(长依赖等待) | 1.623% | 5.385% | 分片写出和读回增加长依赖 |

两项共同节时 +2.635%. 计数覆盖整个 launch, 与尾波更均衡的解释一致. FP16 分段加法改变舍入次序.

## 2. 贪心优化

以下用本轮同卡实测和新采 NCU. 耗时取正逆两序共 14 批合并中位数, G 和加速比按两序配对. 不同批次不混算. 横线表示未独立复测. 等待占比以全部 PC 样本为分母.

**当前瓶颈** HGMMA 达 98.015%, 屏障占等待样本的 89.672%. 只核验尾波同步是否还有收益.

### A. 合并同步

**观察** 屏障等待 89.672%, HGMMA 为 98.015%.

**分析** 尾波有两次包围投票的同步, 仅减少尾段开销可能不足以改变整核耗时.

**策略** 对照[本版代码](../stream_64.cu#L139), 去掉投票前后两个冗余屏障, 保留部分和写后同步及 CTA 投票.

基线 `stream_64`, 优化版 `vote_only`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Barrier(屏障等待) | 89.672% | 89.650% |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 2.538% | 2.567% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 98.015% | 98.184% |
| Warp Instructions(动态 warp 指令, 百万条) | 201.317 | 201.309 |

### 单项结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| A | [vote_only](../../experiments/report/reselection/patches/vote_only.patch) | endpoint | 3929.1 | 3924.1 | +0.374% | 1.0038x | +0.03959% | 未通过两轮 |

**选择** A 两轮收益均不足 1%. 旧 stream_k 同场比本版慢约 0.6%-0.8%. 本轮没有第二个具备独立依据且能与 A 互补的方向, 不扩展组合, 到此停止.

[实测明细、反向消融和预排分支](../../experiments/report/reselection/README.md)

[计时证据与代码指纹](../../experiments/report/mainline/stream_64.md)

## 3. NCU 详细指标

<details>
<summary>展开查看本版 stream_64 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 312 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 312 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 64 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 33792 byte/block |
| `launch__thread_count`(启动线程总数) | 79872 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4264608.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1646664202.9779367 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7022377.333333333 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7034819.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6979853.301282051 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6980873.256410256 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6825758.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7003476.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 98.01467627757414 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 53.51874262641044 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 53.51874262641044 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 53.836932905649974 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 49.788635668062796 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 31.86472682756019 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.969145951055562 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.774648114793752 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.967321078211443 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.11585009434410502 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.12123048486485759 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.3697225804793058 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.09244521582613711 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 9.24452158261371 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 645246.6185897436 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 201316945.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.998429243002864 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.7923936758819357 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 1.7818001629632942 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 4.986818984298919 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.320365686965686 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.283010681502132 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.02077765180924375 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.5997752422840845 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 2.2916947753693164 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 4.986818984298919 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 2.086756828384012 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.64935315913401 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 24.503669069393535 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.51226868469804 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 5.578524379442327 % |
| `dram__bytes_read.sum`(显存读取总量) | 1096135424.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 5.230164268370477 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 257030757340.41675 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 73009152.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3483601110718496 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 34254232.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2281536.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 3.0344980970782207 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 81.24318590149443 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 1.855074970300309 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 76.23383590566088 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 124160.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 648624.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 8388608.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268932096.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 4988892.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 263943204.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4686158.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16901376.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 648624.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 17.69343951977353 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 4.607588567456601 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.0662609224148656 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.1066443756385318 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 77.36533148030317 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.001986099074811828 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.09642488158932354 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 1.1794659022741698 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.28318529699358824 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.24632173547308156 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.032990901784648904 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.09281872889043274 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.000780347585418826 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.04726081302642566 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 265868 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 14316 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 194 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 3510 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 238410 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 299 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 3434 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 831 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 760 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 283 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 13 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 143 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 3098 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 82 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 5 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
