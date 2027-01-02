# FP16 GEMM / 4096x8192x8192 均匀随机输入 / next_a / 双槽重叠与 A 首片预取

**6013.9 us / 耗时为基线的 94.71% / 加速 1.056x** 双槽让下一块搬运与当前块计算重叠, 换槽后先取 A 首片. 共享内存翻倍, 驻留率降低.

[场景路线](README.md) / [上一版](dual_async.md) / [下一版](wgmma_panel.md) / [本版源码](../next_a.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**整步比较** 与保留基线 `dual_async` 同批重配, 节时 +5.291%. 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +5.28996%, 通过. 源码头仍指向[原始直接基线 15_pingpong](../../experiments/report/intermediate/15_pingpong.md). 各项改动共同计时, 不能把整步收益归给最后一项.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../next_a.cu#L30)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程用 cp.async.ca 将 A 和 B 各两个 16 B 向量搬进共享内存, 每个 K32 提交一组. 等待完成并同步后先用 ldmatrix 取 A 首片, 再发下一槽搬运, 随用随取 B. 换槽前排空在途组.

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

[本版关键代码](../next_a.cu#L119)相对基线 [dual_async](../dual_async.cu) 的差分节选.

```diff
@@ -35 +35 @@
-    constexpr int STAGES = 1;
+    constexpr int STAGES = 2;
@@ -62 +62,26 @@
-        CP_ASYNC_WAIT_GROUP(0);
@@ -106,2 +113,11 @@
-        load_tile(k, 0);
    // ...
+    CP_ASYNC_WAIT_GROUP(0);
    // ...
+    read_a(0, 0);
    // ...
+        load_tile(i * 32, i % STAGES);
+        compute_tile((i + 1) % STAGES);
+        CP_ASYNC_WAIT_GROUP(0);
@@ -109,2 +125,8 @@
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

**计时批次** 耗时列用各版归档的两序合并中位数. 本步 G 使用 finalL (extra) 中的 dual_async 和 next_a, dual_async 的耗时列来自 cleanL. 历史对照保留在实验记录中. 下方重选另用 single 和 combo 同卡配对. G 和加速比只用同批配对, 不从耗时列反推.

## 2. 贪心优化

以下用本轮同卡实测和新采 NCU. 耗时取正逆两序共 14 批合并中位数, G 和加速比按两序配对. 不同批次不混算. 横线表示未独立复测. 等待占比以全部 PC 样本为分母.

**当前瓶颈** HMMA 达持续峰值的 95.439%, 长依赖只占 1.180%. 先检查搬运和显式片段加载是否仍有余量.

A-E 复测既有对照, F-H 分别检查 B 共享布局和循环展开. 页首及折叠表沿用本版历史采样.

### A. 关闭提前搬运

**观察** 长依赖仅占 1.180%, 换槽屏障占 23.434%. 需验证较低的长依赖是否依赖跨块重叠.

**分析** 串行执行能简化调度, 但会暴露等待全局数据的延迟.

**策略** 对照[本版代码](../next_a.cu#L116), 保留双槽与 A 首片先读, 只取消提前搬下一块. 检查屏障占比降低时长依赖是否反弹.

基线 `next_a`, 优化版 `q06_no_overlap`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Long Scoreboard(长依赖等待) | 1.180% | 19.235% |
| Barrier(屏障等待) | 23.434% | 5.742% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 88.859% |
| Registers per Thread(寄存器/线程) | 82 | 80 |

### B. 增加第三槽

**观察** 屏障占 23.434%, 每 CTA 使用 33 KiB, 长依赖只有 1.180%.

**分析** 多预装一块可能增加在途请求, 但严格等待会限制可重叠的范围.

**策略** 对照[本版代码](../next_a.cu#L35), 轮转三个槽, 仍然等待所有提交组. 新增一个 K32 的存储和序言开销.

基线 `next_a`, 优化版 `q07_slots3`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 49.5 |
| Registers per Thread(寄存器/线程) | 82 | 104 |
| Long Scoreboard(长依赖等待) | 1.180% | 6.048% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 90.245% |

### C. 再提前读取 B 首片

**观察** 短依赖占 3.723%, 每线程已用 82 个寄存器, B 仍在算前读取.

**分析** 若转置加载仍导致 MMA 等待, 提前读取 B 可增加指令间距. 两路片段同时存活可能增加寄存器压力.

**策略** 对照[本版代码](../next_a.cu#L109), 换槽后依次先取 A 和 B 首片再发下一块. 新产物还带 LTC128B 提示, 不能把变化全归给预取.

基线 `next_a`, 优化版 `q09_next_b`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Short Scoreboard(短依赖等待) | 3.723% | 1.025% |
| Long Scoreboard(长依赖等待) | 1.180% | 3.982% |
| Registers per Thread(寄存器/线程) | 82 | 92 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 95.404% |

### D. 把网格按 N 分条

**观察** L2 命中率为 47.715%, DRAM 读取量 3.604 GB, 高于 A 和 B 各读一次所需的约 0.201 GB.

**分析** 缩短 B 的复用距离可能减少显存取数, 但接近饱和的矩阵管线未必再获益.

**策略** 对照[本版代码](../next_a.cu#L32), 每次覆盖 N 方向 2048 列再换条带. 观察 L2 复用与 SM 负载差异.

基线 `next_a`, 优化版 `q10_stripe`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| L2 Sector Hit Rate(二级缓存扇区命中率) | 47.715% | 77.006% |
| DRAM Read(显存读取量, GB) | 3.604 | 1.281 |
| SM Active Cycle Spread(各 SM 活跃周期极差) | 3.805% | 3.773% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 95.419% |

### E. 恢复手动拼装 B

**观察** 普通共享读为 0, 驻留率为 24.628%, 每线程用 82 个寄存器.

**分析** 改回标量加载有可能减少同时存活的寄存器, 也可能破坏矩阵供数.

**策略** 对照[本版代码](../next_a.cu#L86), 保留双槽和 A 首片预取, 仅移除 B 转置片段指令. 检查多出的普通共享访问及短依赖.

基线 `next_a`, 优化版 `q11_scalar_b`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 0 | 134.218 |
| Short Scoreboard(短依赖等待) | 3.723% | 11.237% |
| Achieved Occupancy(实测活跃 warp 占比) | 24.628% | 36.364% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 87.879% |

### F. B 共享面板

**观察** HMMA 为 95.439%, B 读冲突 0.041 百万次.

**分析** 补齐到 136 列增加槽大小. 用 XOR 避免额外列, 代价是地址计算.

**策略** 对照[本版代码](../next_a.cu#L39), 将 B 存成 16x64 面板并作 128 B swizzle, 保留转置加载.

基线 `next_a`, 优化版 `panel_b`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 32 |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0.041 | 0.028 |
| Registers per Thread(寄存器/线程) | 82 | 96 |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 93.543% |

### G. 展开两次

**观察** 动态 warp 指令 409.289 百万条, 寄存器 82.

**分析** 减少循环控制可能缩短发射间隙, 代价是代码体积与寄存器压力.

**策略** 对照[本版代码](../next_a.cu#L120), 只展开 K32 外循环两次.

基线 `next_a`, 优化版 `unroll_two`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Warp Instructions(动态 warp 指令, 百万条) | 409.289 | 297.419 |
| Registers per Thread(寄存器/线程) | 82 | 86 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.628% | 24.548% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 93.295% |

### H. B 交错块

**观察** 共享内存 33 KiB, 驻留率 24.628%.

**分析** 按 8x8 交错也能去掉 padding, 但会改变共享访问顺序.

**策略** 对照[本版代码](../next_a.cu#L39), 改 B 的共享写入和对应读址, 保持原 MMA.

基线 `next_a`, 优化版 `block_b`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 32 |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 0.041 | 0.025 |
| Long Scoreboard(长依赖等待) | 1.180% | 10.016% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 93.023% |

### 单项结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| A | [q06_no_overlap](../../experiments/src/controls/q06_no_overlap.cu) | single | 6015.5 | 6550.0 | -8.870% | 0.9185x | - | 有回退 |
| B | [q07_slots3](../../experiments/src/controls/q07_slots3.cu) | single | 6015.5 | 6369.8 | -5.892% | 0.9444x | - | 有回退 |
| C | [q09_next_b](../../experiments/src/controls/q09_next_b.cu) | single | 6015.5 | 6027.8 | -0.112% | 0.9989x | -0.06504% | 未通过两轮 |
| D | [q10_stripe](../../experiments/src/controls/q10_stripe.cu) | single | 6015.5 | 6010.1 | +0.064% | 1.0006x | - | 主测收益不足 |
| E | [q11_scalar_b](../../experiments/src/controls/q11_scalar_b.cu) | single | 6015.5 | 6530.8 | -8.575% | 0.9210x | - | 有回退 |
| F | [panel_b](../../experiments/report/reselection/patches/panel_b.patch) | single | 6015.5 | 6144.1 | -2.147% | 0.9790x | - | 有回退 |
| G | [unroll_two](../../experiments/report/reselection/patches/unroll_two.patch) | single | 6015.5 | 6167.7 | -2.539% | 0.9752x | - | 有回退 |
| H | [block_b](../../experiments/report/reselection/patches/block_b.patch) | single | 6015.5 | 6164.5 | -2.486% | 0.9757x | - | 有回退 |

**选择** 八项均未过线. D 提高缓存命中率, 整核节时只有 0.064%. C 首轮换序不稳定, 换输入后两序均回退, 不入选.

## 3. 协同优化

I 表示允许一组拷贝在途, 双槽下不能在消费前保证就绪. J 表示 WGMMA SS. 原 B 行跨度 136 个 half, 相邻 K 行相隔 17 个 16 B 向量. MN-major 描述符块内只支持 1、2、4 或 8 个向量的间隔, 不能原样保留. F 和 H 是两种可独立验证的共享布局. J 的 warpgroup 分工、同步和片段写回随指令布局改变, 不另调 CTA 或 K 分块.

### B+I. 三槽与延迟等待

**观察** 屏障等待 23.434%, 长依赖 1.180%.

**分析** 允许一组在途需要第三个安全槽, 多占共享内存.

**策略** 对照[本版代码](../next_a.cu#L117), 稳态等待至多一组在途, 尾段排空. 原直接基线是 q07, 此处对 next_a 重配.

基线 `next_a`, 优化版 `q08_wait1`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 33 | 49.5 |
| Long Scoreboard(长依赖等待) | 1.180% | 2.695% |
| Barrier(屏障等待) | 23.434% | 7.604% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 90.537% |

### F+J. 128 B swizzle 面板与 WGMMA SS

**观察** HMMA 已达 95.439%, 每线程 82 个寄存器, 动态指令 409.289 百万条.

**分析** 显式寄存器片段加载仍占资源. 共享描述符可减少发射次数, 代价是 warpgroup 同步.

**策略** 对照[本版代码](../next_a.cu#L97), B 改用128 B swizzle 面板, 两个 warpgroup 沿 M 分工, 直接从共享内存发射 SS.

基线 `next_a`, 优化版 `wgmma_panel`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 0% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 0% | 91.556% |
| Warp Instructions(动态 warp 指令, 百万条) | 409.289 | 185.336 |
| Registers per Thread(寄存器/线程) | 82 | 58 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.628% | 48.478% |
| Barrier(屏障等待) | 23.434% | 90.249% |

### H+J. 8x8 交错块与 WGMMA SS

**观察** HMMA 已达 95.439%, 每线程 82 个寄存器, 动态指令 409.289 百万条.

**分析** 显式寄存器片段加载仍占资源. 共享描述符可减少发射次数, 代价是 warpgroup 同步.

**策略** 对照[本版代码](../next_a.cu#L97), B 改用8x8 交错块, 两个 warpgroup 沿 M 分工, 直接从共享内存发射 SS.

基线 `next_a`, 优化版 `wgmma_block`. NCU 独立采集.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| HMMA FP16(稠密路径持续峰值, elapsed) | 95.439% | 0% |
| HGMMA FP16(稠密路径持续峰值, elapsed) | 0% | 84.958% |
| Warp Instructions(动态 warp 指令, 百万条) | 409.289 | 183.632 |
| Registers per Thread(寄存器/线程) | 82 | 58 |
| Achieved Occupancy(实测活跃 warp 占比) | 24.628% | 49.36% |
| Barrier(屏障等待) | 23.434% | 21.965% |

### 组合结果

| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| B+I | [q08_wait1](../../experiments/src/controls/q08_wait1.cu) | single | 6015.5 | 6333.6 | -5.298% | 0.9497x | - | 有回退 |
| F+J | [wgmma_panel](../wgmma_panel.cu) | combo | 6009.7 | 4180.2 | +30.444% | 1.4377x | +30.50488% | 进入主线 |
| H+J | [wgmma_block](../../experiments/report/reselection/patches/wgmma_block.patch) | combo | 6009.7 | 4539.2 | +24.487% | 1.3243x | +24.65110% | 两轮过线 |

**选择** F+J 在合规组合中两轮领先, 进入 [wgmma_panel](wgmma_panel.md). 撤掉 J 后, combo 同批的 F 和 H 分别回退约 2.16% 和 2.51%. 仅保留 J 无合法原布局, 不虚构计时.

**旧分支** [mma_prepacked](../../experiments/report/intermediate/mma_prepacked.md) 回退, 已归档. consumer_unroll 对本版复测仅节时 0.986%. wgmma_wide 同场略快, 但需要 B 预排并同时改变 CTA、warp 分块、流水和指令, 超出三项. 不继承旧分支加速比.

[实测明细、反向消融和预排分支](../../experiments/report/reselection/README.md)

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
