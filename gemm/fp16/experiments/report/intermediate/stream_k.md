# FP16 GEMM / 4096x8192x8192 均匀随机输入 / 归档中间版 / stream_k / Stream-K 分摊尾波

**3969.3 us / 耗时为基线的 97.82% / 加速 1.022x** 只拆最后 20 个输出块, 由不同 CTA 分担 K 区间.

[场景路线](../../../mainline/report/README.md) / [归档配对基线](wgmma_persistent.md) / [本版源码](../../src/intermediate/stream_k.cu) / [原始顺序](README.md)

[独立 CUDA 版](../standalone/README.md)重新编译并采样. 本步节时 +2.18195%. 新输入独立复测节时 +3.13159%, 通过. **归档原因** 预排分支超过本轮独立变量上限或未过线. 本页加速比仅对应页首配对基线. 现行路线与候选比较见 [next_a 重选](../reselection/README.md).

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003304 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | packed 物理布局 [1024, 8192, 8] 按 [K/8, N, 8] 连续 |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 首段覆盖写回, 拆分块后续段用 half2 原子累加 |
| `scale` | 辅助输入 | [8192] | FP16 | 实际读取每列系数, 均为 1 |
| `locks` | 工作区 | [65536] | int32 | Stream-K 分片归约同步 |

B 预排与工作区初始化在计时外, GEMM 内的写回计入耗时.

**[执行分工](../../src/intermediate/stream_k.cu#L110)** 156 个 CTA 先处理 13 轮整块任务, 再沿 K 分担余下 20 块. 128 个线程搬运和计算. 每 K32 每线程搬 2 个 A 和 8 个 B 的 16 B 向量, 每线程累加 128 个 FP16 元素. 4 个 warp 组成一个 warpgroup, 用共享内存描述符共同发射. 每 K32 沿 N 切 4 段, 沿 K 做 2 步, 共 8 条 WGMMA.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 156x1x1 / 128x1x1 | 寄存器/线程 | 144 |
| CTA Tile | 64x256x32 | SMEM/CTA | 93 KiB, 另有驱动保留 1 KiB |
| [源码 Warp Tile](../../src/intermediate/stream_k.cu#L12) | 64x64x32 | 实测 Occupancy | 12.496% |
| [单条 WGMMA](../../src/intermediate/stream_k.cu#L33) | 64x64x16 | Warpgroup Tile | 64x256x32 |
| Pipeline Stages | 3 | 计算路径 | HGMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 4059.2 | 3969.3 | - | - |
| 有效计算吞吐 (TFLOP/s) | 135.43 | 138.50 | 158.15 | 87.58% |
| DRAM 读写带宽 (GB/s) | 448.98 | 460.84 | 4814.30 | 9.57% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../mainline/stream_k.md)估算, HGMMA FP16 每 SM 每周期 1024 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 仅估算矩阵主数据, 忽略 scale 和工作区流量. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 3476.2 us, 访存 55.8 us, 下界 3476.2 us. 实际 DRAM 读写为最低量的 7.35 倍, 带宽仅占峰值 9.57%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../../src/intermediate/stream_k.cu#L116)相对基线 [wgmma_persistent](../../src/intermediate/wgmma_persistent.cu) 的差分节选.

```diff
@@ -84,2 +115,3 @@
-    for (unsigned tile = blockIdx.x; tile < (4096 / BM) * (8192 / BN); tile += gridDim.x) {
+    while (scheduler.next()) {
+        unsigned tile = scheduler.tile, first = scheduler.first, iters = scheduler.count;
@@ -156,0 +189,8 @@
+                do { LD_ACQUIRE_GPU(state, lock); } while (state > (scheduler.rank ? -1 : 0));
@@ -185 +225,6 @@
+            if (scheduler.rank == 0) *dest = val;
+                    atomicAdd(reinterpret_cast<half2 *>(dest) + j, reinterpret_cast<half2 *>(&val)[j]);
@@ -187,0 +233,5 @@
+            if (scheduler.rank == 0) __stcg(lock, 1 - int(scheduler.parts));
+            else atomicAdd(lock, 1);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Atomic and Reduction Sectors(全局原子及归约扇区) | 0 | 635035 | 原子累加带来额外归约流量 |
| Registers per Thread(寄存器/线程) | 163 | 144 | 检查调度状态带来的资源变化 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 4.545% | 0.568% | 检查尾波是否更加均衡 |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 94.951% | 97.785% | 整核矩阵管线利用率, 无分阶段计数 |

节时 +2.182%. 整核活跃周期极差缩小, 与尾波更均衡的解释一致. 代价是锁同步和归约顺序改变.

## 2. 贪心优化

列出 6 个可由本轮直接配对的单项. 耗时与加速比口径同上.

### A. 复用写回缓冲

**观察** 每 CTA 动态共享内存为 93 KiB, 实测 Occupancy 为 12.496%. 写回与主循环各有独立空间.

**分析** 主循环结束后 A/B 槽可以让给写回, 但寄存器或网格大小也可能限制驻留率.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L17), 让写回区复用主循环存储. 必须确保所有异步读取已完成, 核对冲突和同步等待.

基线 `stream_k` / A `c04_reuse`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 93 | 61 |
| Achieved Occupancy(实测活跃 warp 占比) | 12.496% | 12.495% |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0.255 | 0 |
| Barrier(屏障等待) | 82.953% | 82.928% |

### B. 恢复 N 行 K 列的连续权重

**观察** 全局读共 335.58 百万扇区, 长依赖占 1.597%. 每个线程读取 16 B 对齐的 B 向量.

**分析** 恢复按列连续的 K 数据能简化部分上游布局, 但同一 warp 的相邻列会跨大步长取数.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L140), 改回列号优先的地址, 同时调整计时外 pack_b. 检查全局读扇区和长依赖, 不把预排耗时计入收益.

基线 `stream_k` / B `c05_no_flat`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Sectors(全局读, 百万扇区) | 335.58 | 604.015 |
| Long Scoreboard(长依赖等待) | 1.597% | 38.418% |
| L2 Sector Hit Rate(二级缓存扇区命中率) | 68.1% | 87.494% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 97.785% | 86.575% |

### C. 关闭消费端展开

**观察** 动态 warp 指令为 318.4 百万条, 寄存器为 144 个/线程. 三级循环目前完全展开.

**分析** Stream-K 分片长度不同, 展开后的尾段可能有额外控制成本. 关闭展开则需要动态选择阶段.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L14), 将消费端展开系数改回 1, 观察指令数和寄存器是否反而增加.

基线 `stream_k` / C `c06_no_unroll`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 318.4 | 363.311 |
| Registers per Thread(寄存器/线程) | 144 | 162 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 0.568% | 0.563% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 97.785% | 95.389% |

### D. 改用 B 滚动指针

**观察** ALU 活跃占持续峰值的 9.217%, 每个 K32 都重新构造 B 的取址坐标.

**分析** 跨 K 块的地址增量固定, 滚动指针可能减少整数运算, 但会引入跨迭代依赖.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L140), 在每段开头计算基址, 每步按 K32 递增, 分片起点重新定位. 检查 ALU 活跃度和寄存器成本.

基线 `stream_k` / D `c07_advance`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 318.4 | 289.364 |
| ALU Active(ALU 活跃, 持续峰值 elapsed) | 9.217% | 7.915% |
| Registers per Thread(寄存器/线程) | 144 | 128 |
| Barrier(屏障等待) | 82.953% | 83.058% |

### E. 置换 B 的共享列序

**观察** 共享读冲突有 0.255 百万次, 共享写冲突为 0.002125 百万次. 当前 B 保持线性列序.

**分析** 置换列可能让相邻线程落入不同 bank, 代价是写回和列缩放也要匹配相同映射.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L138), 开启 B 列置换并补齐逆映射. 对照共享冲突以及地址计算增加的指令与寄存器.

基线 `stream_k` / E `c08_permute`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0.255 | 0.261 |
| Shared Store Bank Conflicts(共享内存写冲突, 百万次) | 0.002125 | 0.002713 |
| Warp Instructions(动态 warp 指令, 百万条) | 318.4 | 319.76 |
| Registers per Thread(寄存器/线程) | 144 | 167 |

### F. 沿 M 每 36 块分组

**观察** L2 命中率为 68.1%, DRAM 读取 1.904 GB, 大于 A/B 各读一次的约 0.201 GB.

**分析** 把复用 B 的 M 向块安排得更近有助于缓存复用, 但 HGMMA 已接近峰值, 未必缩短整核耗时.

**策略** 对照[本版代码](../../src/intermediate/stream_k.cu#L117), 把分组从 1 改成 36, 保持 Stream-K. 除 L2 外还要看尾部负载是否恶化.

基线 `stream_k` / F `c09_raster`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| L2 Sector Hit Rate(二级缓存扇区命中率) | 68.1% | 83.27% |
| DRAM Read(显存读取量, GB) | 1.904 | 0.8 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 0.568% | 0.493% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 97.785% | 97.783% |

### 实测结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |
|---|---|---:|---:|---:|---|
| A | [c04_reuse](../../src/controls/c04_reuse.cu) | 3955.3 | 1.003x | +0.305% | 主测收益不足 |
| B | [c05_no_flat](../../src/controls/c05_no_flat.cu) | 4562.3 | 0.870x | -14.958% | 有回退 |
| C | [c06_no_unroll](../../src/controls/c06_no_unroll.cu) | 4053.2 | 0.978x | -2.280% | 有回退 |
| D | [c07_advance](../../src/controls/c07_advance.cu) | 3949.0 | 1.005x | +0.495% | 主测收益不足 |
| E | [c08_permute](../../src/controls/c08_permute.cu) | 3959.5 | 1.002x | +0.235% | 有回退 |
| F | [c09_raster](../../src/controls/c09_raster.cu) | 3980.3 | 0.996x | -0.430% | 有回退 |

**选择** A 到 F 没有单项通过. 本轮未采集同基线组合. [旧模板版的方形 Stream-K](../mainline/validation.md) 相对当时终点节时 0.63570%, 该结果只作历史记录. 该分支已归档.

[计时证据与代码指纹](../mainline/stream_k.md)

## 3. NCU 详细指标

<details>
<summary>展开查看本版 stream_k 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 156 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 128 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 156 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 128 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 144 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 96256 byte/block |
| `launch__thread_count`(启动线程总数) | 19968 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 16.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4283744.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1643166130.208073 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7038903.051282051 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7050327.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 7025625.730769231 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 7025783.41025641 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6992584.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7032517.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 97.78456046503953 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 26.320293955768214 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 26.320293955768214 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 26.36944332292419 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.495681713884828 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.99723629688629 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.004779355694298 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.939251004887481 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 2.0000956005730868 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.15059621379796176 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.15145270197641142 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5810096939896688 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.14526012052066384 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 14.526012052066385 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1020512.0673076923 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 318399765.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.99946819998438 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.5627630710827236 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.5579863990243905 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 9.234213767923164 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 5.640015259106812 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 5.629502971177922 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.5615398860182954 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.528045458991118 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 9.234213767923164 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 3.3873412503432 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.491789770406587 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 24.446140116259883 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.447445680993876 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.377411998710421 % |
| `dram__bytes_read.sum`(显存读取总量) | 1904347392.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 9.045885299228413 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 444552100218.8739 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 69793280.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3315266994820094 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 59510856.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2181040.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 68.10006150902964 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 42673.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131092.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17552672.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 211488.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 563968.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 335579763.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 335579763.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097172.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 20973908.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131092.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 31.999732973737967 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.21888850982774252 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.013804535116699773 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.6689722135198539 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 11.426288093906095 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0012067605107914325 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.003814832893910188 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.016379141160713703 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0005343119624534057 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.03600444498056749 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.13020097444268705 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.1840594004152973 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0017734992704724372 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.06294622982830622 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 8.450439060561798e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 267712 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 4275 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 268 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 12981 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 222076 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 75 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 334 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 4 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 695 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 3577 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 77 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 1238 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 19511 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 2538 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 52 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 4 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
