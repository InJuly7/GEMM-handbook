# FP16 GEMM / 4096x8192x8192 均匀随机输入 / dual_async / A 的 XOR 与 B 异步搬运

**6347.3 us / 耗时为基线的 96.51% / 加速 1.036x** B 用转置矩阵加载, A 用 XOR 寻址. 双路异步搬运省掉寄存器中转, 仍需等待本组完成.

[场景路线](README.md) / [上一版](matrix_b_async_a.md) / [下一版](next_a.md) / [本版源码](../dual_async.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**分步实测** 以 `matrix_b_async_a` 为基线, 节时 +3.48991%. [重编译和新输入复测](../../experiments/report/mainline/dual_async.md)节时 +3.53650%, 通过. 耗时与 NCU 列取各版归档. 加速比仅用本步同批计时, 不能用展示耗时反推.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../dual_async.cu#L30)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. 等待完成并做 CTA 同步后, 用 ldmatrix 取 A 和转置 B.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 80 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16.5 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 36.21% |
| Pipeline Stages | 1 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6522.6 | 6347.3 | - | - |
| 有效计算吞吐 (TFLOP/s) | 84.29 | 86.61 | 105.43 | 82.15% |
| DRAM 读写带宽 (GB/s) | 505.18 | 534.67 | 4814.30 | 11.11% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/dual_async.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.66 倍, 带宽仅占峰值 11.11%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../dual_async.cu#L59)相对基线 [matrix_b_async_a](../matrix_b_async_a.cu) 的差分节选.

```diff
@@ -47 +47 @@
-            const int st_smem_A_c = tid % (16 / elems) * elems;
+            const int st_smem_A_c = tid % (16 / elems) * elems ^ ((st_smem_A_r & 4) << 1);
@@ -59 +59 @@
-            *reinterpret_cast<int4 *>(st_smem_B) = *reinterpret_cast<const int4 *>(ld_gmem_B);
+            CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)), ld_gmem_B, 16);
@@ -75 +75 @@
-                const int ld_smem_A_c = (lane / 16) * 8;
+                const int ld_smem_A_c = (lane / 16) * 8 ^ ((ld_smem_A_r & 4) << 1);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 134.247 | 0.048 | A 同步调整共享读写地址 |
| Global Load Instructions(普通全局读, 百万条) | 8.389 | 0 | B 不再经寄存器中转 |
| LDGSTS via L1(经 L1, 百万条) | 8.389 | 16.777 | 两路共用异步组 |
| Registers per Thread(寄存器/线程) | 75 | 80 | 每线程寄存器增加 |
| Barrier(屏障等待) | 13.654% | 16.712% | 屏障样本占比上升 |

两项共同节时 +3.490%. 单改 XOR 回退, 单改 B 异步也未达到门槛. 详见[基线上的消融](matrix_b_async_a.md).

**计时批次** 耗时列用各版归档的两序合并中位数. 本步用 followup, 方向 B 用 cleanL, A 和 C 及下方组合用 finalL (extra), 其中 dual_async 另有同批计时. G 和加速比只用同批配对, 不从耗时列反推.

## 2. 贪心优化

**当前瓶颈** 长依赖和屏障分别占 17.524% 和 16.712%. 当前只有一个缓冲槽, 计算期间不能覆盖同一槽的数据.

该批次只有 3 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. 只增加一个缓冲槽

**观察** 动态共享内存为 16.5 KiB/CTA, 屏障占 16.712%, 当前计算与下一块写入共用同一地址.

**分析** 若要重叠读写, 首先要分开两块数据. 仅增加容量本身并不会隐藏等待.

**策略** 在[本版计算循环](../dual_async.cu#L107)分配两个槽交替使用, 暂不提前搬运, 隔离容量和地址轮转的代价.

基线 `dual_async` / A `14_slots`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.21% | 36.146% |
| Long Scoreboard(长依赖等待) | 17.524% | 19.188% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 88.632% |

### B. 按 N 方向分条

**观察** L2 命中率为 48.414%, DRAM 读 3.598 GB, 远超 A 和 B 合计约 0.201 GB.

**分析** 跨多个 M 块复用 B 时, 如果工作集过宽, 数据可能在再次访问前被逐出.

**策略** 在[本版计算循环](../dual_async.cu#L32)把 N 划为 2048 列宽的条带, 缩短 B 复用距离. 需留意调度变化对 A 复用和尾波的影响.

基线 `dual_async` / B `q04_stripe`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| L2 Sector Hit Rate(二级缓存扇区命中率) | 48.414% | 77.214% |
| DRAM Read(显存读取量, GB) | 3.598 | 1.267 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 4.012% | 3.808% |

### C. 反向消融 B 转置加载

**观察** 普通共享读已为 0, 寄存器仍有 80 个/线程. 早期同步路径中转置加载曾回退.

**分析** 双路异步搬运改变了寄存器和指令开销, 早期结论需要在当前布局重新验证.

**策略** 在[本版计算循环](../dual_async.cu#L89)保留 A 矩阵加载, 仅把 B 改回标量读与手动组装, 检验节省寄存器能否补偿额外共享读.

基线 `dual_async` / C `q05_no_ld_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Registers per Thread(寄存器/线程) | 80 | 68 |
| Shared Loads(普通共享读, 百万条) | 0 | 134.218 |
| Short Scoreboard(短依赖等待) | 2.885% | 10.662% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 82.4% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | dual_async | 6347.3 | 1.000x | - | 本版 |
| A | [14_slots](../../experiments/src/intermediate/14_slots.cu) | 6549.6 | 0.970x | -3.136% | 复测未过线 |
| B | [q04_stripe](../../experiments/src/controls/q04_stripe.cu) | 6335.0 | 1.002x | +0.179% | 主测收益不足 |
| C | [q05_no_ld_b](../../experiments/src/controls/q05_no_ld_b.cu) | 6972.9 | 0.911x | -9.816% | 有回退 |

**选择** A 只付出了容量代价, B 虽减少显存读取却未达门槛, C 的反向消融回退. 单项都未过线, 继续核对组合.

## 3. 协同优化

另记 D 为提前搬运下一块, E 和 F 分别为提前取 A 或 B 的首个 K16 片段. D 依赖双槽 A 防止覆盖. 以下直接与 dual_async 配对, 使用各组合自己的 NCU 计数.

### A+D. 双槽与跨块重叠

**观察** 本版屏障占 16.712%, A 只增加槽数仍回退.

**分析** 双槽分离当前读和下一块写, 允许计算与搬运并行, 但仍要等待最慢的一组.

**策略** 在[本版循环](../dual_async.cu#L107)计算当前槽前发出下一槽搬运, 换槽前排空并同步. 检查短依赖是否增加.

基线 `dual_async` / A+D `15_pingpong`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 2.885% | 12.283% |
| Barrier(屏障等待) | 16.712% | 18.925% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 87.994% |
| Registers per Thread(寄存器/线程) | 80 | 76 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 |

### A+E. 双槽与 A 首片先读

**观察** 本版短依赖占 2.885%, HMMA 达到 90.67%. 仅用双槽未能提速.

**分析** 把 A 片段读取移到计算入口前可能调整发射顺序, 但没有下一块在途数据可供重叠.

**策略** 在[本版循环](../dual_async.cu#L109)在双槽上只提前取 A 首片, 保留逐块等待, 作为关闭 D 的消融. 片段占用寄存器的时间变长.

基线 `dual_async` / A+E `q06_no_overlap`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 2.885% | 5.755% |
| Barrier(屏障等待) | 16.712% | 5.837% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 88.658% |
| Registers per Thread(寄存器/线程) | 80 | 80 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 |

### A+D+E. 重叠并先读 A 首片

**观察** 本版可发射 warp 为 0.21 个/调度器/活跃周期, 双槽单项没有缩短耗时.

**分析** 提前取 A 首片可将片段读取和使用隔开. 关闭 D 或 E 后的两项组合均回退, 支持两者存在依赖.

**策略** 在[本版循环](../dual_async.cu#L109)双槽换槽同步后先读 A 首片, 再发下一块搬运, 最后消费片段. 注意寄存器与驻留率代价.

基线 `dual_async` / A+D+E `next_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 2.885% | 3.685% |
| Barrier(屏障等待) | 16.712% | 23.339% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 95.416% |
| Registers per Thread(寄存器/线程) | 80 | 82 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.21% | 24.629% |

### A+D+F. 重叠并先读 B 首片

**观察** 本版长依赖占 17.524%, 短依赖占 2.885%. 单独增加缓冲槽没有带来收益.

**分析** B 首片也在 MMA 输入链上, 但转置加载和 A 的片段宽度不同, 提前量的效果可能不同.

**策略** 在[本版循环](../dual_async.cu#L109)换槽后先取 B 首片, 再发下一块搬运. 保持 A 随用随取, 以 A+D 对照提前取 B 的寄存器代价.

基线 `dual_async` / A+D+F `q12_only_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 2.885% | 10.615% |
| Barrier(屏障等待) | 16.712% | 14.136% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 92.006% |
| Registers per Thread(寄存器/线程) | 80 | 72 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 |

### 组合结果

| 组合 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| A+D | [15_pingpong](../../experiments/src/intermediate/15_pingpong.cu) | 6520.1 | 0.974x | -2.693% | 复测未过线 |
| A+E | [q06_no_overlap](../../experiments/src/controls/q06_no_overlap.cu) | 6550.4 | 0.969x | -3.167% | 有回退 |
| A+D+E | [next_a](../next_a.cu) | 6013.9 | 1.056x | +5.291% | 复测通过 |
| A+D+F | [q12_only_b](../../experiments/src/controls/q12_only_b.cu) | 6242.8 | 1.017x | +1.674% | 待独立复测 |

**选择** `next_a` 在所列组合中历史节时最多, 复测通过.

**保留路线** 下一步为 [next_a](next_a.md), 以本版为基线节时 +5.291%, 加速 1.056x. 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +5.28996%, 通过.

## 4. NCU 详细指标

<details>
<summary>展开查看本版 dual_async 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 8.752136752136751 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 80 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17920 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 6855904.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1660872487.90726 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 11386782.333333334 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 11407349.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 11058537.217948718 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 11056168.32051282 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 10919375.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 11375797.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 90.67039584274085 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 44.43716569975123 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 44.43716569975123 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 45.765975938928506 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 37.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 36.21010800420124 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 23.174469122688794 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 23.868662121431928 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 22.895426214735735 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 5.793095737230875 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.20956873685975044 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.21733019047937024 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.3561280154125451 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.08901347448694595 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 8.901347448694596 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 984352.8205128205 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 307118080.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 0.5409840084754451 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.5252765953820894 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 2.1287886970912604 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 11.739210494713875 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 11.3983637677469 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.9650049647596128 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.1367896351544585 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 2.1287886970912604 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 0.544783720563069 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 23.345431066360916 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 22.66759896068521 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 23.309552446876488 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 10.879520752297529 % |
| `dram__bytes_read.sum`(显存读取总量) | 3598040064.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 10.678949542584856 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 524808991491.1294 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67578112.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.20057120971267434 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 112438752.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2111816.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 1.2613439559936523 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 48.41383662302747 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.004524737596511842 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 81.50769648742752 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 67108864.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 12146.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268423310.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4196070.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 11.109494641364101 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 1.917480278194365 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.703863925454117 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 10.830208911337678 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 34.58636385499305 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 1.3865155397002666 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.11501137509945951 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.3542511331207814 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.010835277807024403 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.0072990699086850595 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.03825162423833669 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.018256081910301942 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 421182 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 73807 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 12153 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 17721 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 70388 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 221654 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 8809 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 776 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 8680 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 44 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 280 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 117 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 6675 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 70 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/dual_async.md)
