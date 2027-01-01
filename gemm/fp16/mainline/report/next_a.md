# FP16 GEMM / 4096x8192x8192 均匀随机输入 / next_a / 双槽重叠与 A 首片预取

**6013.9 us / 耗时为基线的 94.71% / 加速 1.056x** 双槽让下一块搬运与当前块计算重叠, 换槽后先取 A 首片. 共享内存翻倍, 驻留率降低.

[场景路线](README.md) / [上一版](dual_async.md) / [下一版](mma_prepacked.md) / [本版源码](../next_a.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**整步比较** 与保留基线 `dual_async` 同批重配, 节时 +5.291%. 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +5.28996%, 通过. 源码头仍指向[原始直接基线 15_pingpong](../../experiments/report/intermediate/15_pingpong.md). 各项改动共同计时, 不能把整步收益归给最后一项.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../next_a.cu#L23)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. 等待完成并同步后先用 ldmatrix 取 A 首片, 再发下一槽搬运, 随用随取 B. 换槽前排空在途组.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 82 |
| CTA Tile | 128x128x32 | SMEM/CTA | 33 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 24.629% |
| Pipeline Stages | 2 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 6347.3 | 6013.9 | - | - |
| 有效计算吞吐 (TFLOP/s) | 86.61 | 91.41 | 105.43 | 86.70% |
| DRAM 读写带宽 (GB/s) | 534.67 | 564.75 | 4814.30 | 11.73% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/next_a.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.68 倍, 带宽仅占峰值 11.73%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../next_a.cu#L93)相对基线 [dual_async](../dual_async.cu) 的差分节选.

```diff
@@ -29 +29 @@
-    constexpr int STAGES = 1;
+    constexpr int STAGES = 2;
@@ -47,0 +48,49 @@
+    CP_ASYNC_WAIT_GROUP(0);
    // ...
+    read_a(0, 0);
    // ...
+        load_tile(i * 32, i % STAGES);
+        compute_tile((i + 1) % STAGES);
@@ -49,30 +97,0 @@
-        load_tile(k, 0);
@@ -80,2 +99,8 @@
-        compute_tile(0);
    // ...
+        read_a((i + 2) % STAGES, 0);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16.5 | 33 | 双槽避免覆盖在用数据 |
| Long Scoreboard(长依赖等待) | 17.524% | 1.178% | 提前搬运下一块 |
| Short Scoreboard(短依赖等待) | 2.885% | 3.685% | 首片预取后仍有短依赖 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 90.67% | 95.416% | 矩阵路径供数改善 |
| Achieved Occupancy(实测活跃 warp 占比) | 36.21% | 24.629% | 驻留率降低 |

三项合计节时 +5.291%. 只启用双槽或再加重叠都慢于 dual_async. 关闭重叠的 q06 与改为先取 B 的 q12 见 [dual_async 的组合实测](dual_async.md).

**计时批次** 耗时列用各版归档的两序合并中位数. 本步 G 使用 finalL (extra) 中的 dual_async 和 next_a, dual_async 的耗时列来自 cleanL. 下方对照也用 finalL, 三槽放宽等待直接对 next_a 重算. G 和加速比只用同批配对, 不从耗时列反推.

## 2. 贪心优化

**当前瓶颈** HMMA 已达到持续峰值的 95.416%. 余下空间有限, 先用反向消融确认重叠和片段加载的作用, 再看增加流水深度是否值得.

本版有 5 个直接配对的单项, 全部列出.

### A. 关闭提前搬运

**观察** 长依赖仅占 1.178%, 换槽屏障占 23.339%. 需验证较低的长依赖是否依赖跨块重叠.

**分析** 串行执行能简化调度, 但会暴露等待全局数据的延迟.

**策略** 在[本版计算循环](../next_a.cu#L90)保留双槽与 A 首片先读, 只取消提前搬下一块. 检查屏障占比降低时长依赖是否反弹.

基线 `next_a` / A `q06_no_overlap`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Long Scoreboard(长依赖等待) | 1.178% | 19.318% |
| Barrier(屏障等待) | 23.339% | 5.837% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 88.658% |
| Registers per Thread(寄存器/线程) | 82 | 80 |

### B. 增加第三槽

**观察** 屏障占 23.339%, 每 CTA 使用 33 KiB, 长依赖只有 1.178%.

**分析** 多预装一块可能增加在途请求, 但严格等待会限制可重叠的范围.

**策略** 在[本版计算循环](../next_a.cu#L29)轮转三个槽, 仍然等待所有提交组. 新增一个 K32 的存储和序言开销.

基线 `next_a` / B `q07_slots3`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 49.5 |
| Registers per Thread(寄存器/线程) | 82 | 104 |
| Long Scoreboard(长依赖等待) | 1.178% | 6.226% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 90.179% |

### C. 再提前读取 B 首片

**观察** 短依赖占 3.685%, 每线程已用 82 个寄存器, B 仍在算前读取.

**分析** 若转置加载仍导致 MMA 等待, 提前读取 B 可增加指令间距. 两路片段同时存活可能增加寄存器压力.

**策略** 在[本版计算循环](../next_a.cu#L83)换槽后依次先取 A 和 B 首片再发下一块. 新产物还带 LTC128B 提示, 不能把变化全归给预取.

基线 `next_a` / C `q09_next_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 3.685% | 0.997% |
| Long Scoreboard(长依赖等待) | 1.178% | 4.016% |
| Registers per Thread(寄存器/线程) | 82 | 92 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 95.387% |

### D. 把网格按 N 分条

**观察** L2 命中率为 48.029%, DRAM 读取量 3.605 GB, 高于 A 和 B 各读一次所需的约 0.201 GB.

**分析** 缩短 B 的复用距离可能减少显存取数, 但接近饱和的矩阵管线未必再获益.

**策略** 在[本版计算循环](../next_a.cu#L25)每次覆盖 N 方向 2048 列再换条带. 观察 L2 复用与 SM 负载差异.

基线 `next_a` / D `q10_stripe`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| L2 Sector Hit Rate(二级缓存扇区命中率) | 48.029% | 76.882% |
| DRAM Read(显存读取量, GB) | 3.605 | 1.28 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.800% | 3.796% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 95.387% |

### E. 恢复手动拼装 B

**观察** 普通共享读为 0, 驻留率为 24.629%, 每线程用 82 个寄存器.

**分析** 改回标量加载有可能减少同时存活的寄存器, 也可能破坏矩阵供数.

**策略** 在[本版计算循环](../next_a.cu#L67)保留双槽和 A 首片预取, 仅移除 B 转置片段指令. 检查多出的普通共享访问及短依赖.

基线 `next_a` / E `q11_scalar_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 0 | 134.218 |
| Short Scoreboard(短依赖等待) | 3.685% | 11.155% |
| Achieved Occupancy(实测活跃 warp 占比) | 24.629% | 36.364% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 87.929% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | next_a | 6013.9 | 1.000x | - | 本版 |
| A | [q06_no_overlap](../../experiments/src/controls/q06_no_overlap.cu) | 6550.4 | 0.918x | -8.931% | 有回退 |
| B | [q07_slots3](../../experiments/src/controls/q07_slots3.cu) | 6372.4 | 0.944x | -5.974% | 有回退 |
| C | [q09_next_b](../../experiments/src/controls/q09_next_b.cu) | 6023.4 | 0.998x | -0.154% | 有回退 |
| D | [q10_stripe](../../experiments/src/controls/q10_stripe.cu) | 6009.2 | 1.000x | +0.039% | 主测收益不足 |
| E | [q11_scalar_b](../../experiments/src/controls/q11_scalar_b.cu) | 6527.7 | 0.921x | -8.558% | 有回退 |

**选择** 五项均未达标. D 改善缓存复用却几乎没有节时. 下一版切换实现和 B 布局, 另做同卡配对.

## 3. 协同优化

F 为将稳态等待放宽到 wait_group 1. 双槽只有一个待完成的组, 直接放宽可能过早读取. 因而与 B 的三槽一起检验.

### B+F. 三槽并允许一组在途

**观察** 本版长依赖占 1.178%, 屏障占 23.339%. B 增加缓冲却仍要求所有组完成.

**分析** 三槽可保留最新的一组在途, 同时保证更早的消费槽就绪. [q08 的直接基线](../../experiments/report/controls/q07_slots3.md)是 q07_slots3, 相对它的改善未能抵消三槽开销.

**策略** 在[本版循环](../next_a.cu#L91)改为三槽并在稳态等待至多一组未完成, 尾段仍排空. 下表直接比较 next_a 和 q08, 两组输入均回退.

基线 `next_a` / B+F `q08_wait1`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 49.5 |
| Long Scoreboard(长依赖等待) | 1.178% | 2.703% |
| Barrier(屏障等待) | 23.339% | 7.642% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.416% | 90.488% |

### 组合结果

| 组合 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| B+F | [q08_wait1](../../experiments/src/controls/q08_wait1.cu) | 6331.6 | 0.950x | -5.289% | 有回退 |

**选择** 无过线组合.

**下一版** [mma_prepacked](mma_prepacked.md) 相对本版的配对加速比为 0.850x, 节时 -17.59176%, 新输入复测 -17.61170%. 这是实现切换, 未通过性能准入. [配对证据](../../experiments/report/mainline/mma_prepacked.md).

## 4. NCU 详细指标

<details>
<summary>展开查看本版 next_a 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 2048 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 64 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 32 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 13.128205128205128 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 82 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 34816 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 6503808.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1663713986.2267358 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 10820476.333333334 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 10834455.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 10509450.333333334 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 10509806.358974358 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 10401763.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 10812624.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 95.41576819108563 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 46.56026150533678 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 46.56026150533678 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 47.936583271309054 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.62857293949679 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.762286681277947 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.222963409255332 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.595485815972292 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.940359052982553 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.21070490620916443 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.21808238559637957 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.49927571428967366 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.12482496400925482 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 12.482496400925482 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1311822.7692307692 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 409288704.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.4295142494123099 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 1.3884710326878662 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 3.8933152853620125 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 12.34548691872749 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 11.991031903408526 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.0478831237974848 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 3.0708824106564334 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 3.8933152853620125 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 1.4335114930317778 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.559064798012532 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.853942047771408 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.529493140921183 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 11.49177666483155 % |
| `dram__bytes_read.sum`(显存读取总量) | 3605286144.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 11.279784949006268 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 554334651945.4448 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67757568.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.21199171582528034 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 112665192.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2117424.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 1.2076528255756087 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 48.029054764375026 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.005997717380523681 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 78.35751827607626 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 67108864.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 16100.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268419356.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4185800.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.3505151835256553 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 1.1579478288243064 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.9011764017064587 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 7.420072976330213 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 18.742312609237786 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.14661481179612548 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.03597318644511214 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.688040374944671 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.030944610807487536 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.0237406413657092 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.02899855546357536 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.04173109977458317 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 6.841037730793189e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 400259 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 4716 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 14749 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 24319 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 93415 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 237427 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 1895 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 431 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 8792 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 316 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 458 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 518 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 12838 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 383 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/next_a.md)
