# FP16 GEMM / 4096x8192x8192 均匀随机输入 / ldmatrix_a / A 的矩阵片段加载

**8437.9 us / 耗时为基线的 93.85% / 加速 1.066x** ldmatrix.x4 接管 A 的片段加载, 普通共享读减半. B 仍按行距 128 手动拼装.

[场景路线](README.md) / [上一版](mma.md) / [下一版](pad_b.md) / [本版源码](../ldmatrix_a.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `mma` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +6.12416%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.003318 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../ldmatrix_a.cu#L19)** 8 个 warp 排成 2x4, 各管 64x32 输出. 每个 K32 分两次 K16, 每次由全 warp 执行 4x4 条 m16n8k16. 每线程累加 64 个 FP16 元素, 以相隔 8 行的两组 half2 分片写回. 每线程在两个 K16 面板各搬 A 和 B 的一个 16 B 向量, 再由 warp 用 ldmatrix.x4 分发 A.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 64 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 48.046% |
| Pipeline Stages | 1 | 计算路径 | HMMA FP16 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 8990.9 | 8437.9 | - | - |
| 有效计算吞吐 (TFLOP/s) | 61.15 | 65.15 | 105.43 | 61.80% |
| DRAM 读写带宽 (GB/s) | 373.57 | 387.80 | 4814.30 | 8.06% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/ldmatrix_a.md)估算, HMMA FP16 每 SM 每周期 682.667 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 5214.4 us, 访存 55.8 us, 下界 5214.4 us. 实际 DRAM 读写为最低量的 13.17 倍, 带宽仅占峰值 8.06%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../ldmatrix_a.cu#L56)相对基线 [mma](../mma.cu) 的差分节选.

```diff
+#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
+    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))
-#pragma unroll
-                for (int h = 0; h < 4; ++h) {
-                    int r = m + 16 * i + (h % 2) * 8, c = (lane % 4) * 2 + (h / 2) * 8;
-                    ra[i][h] = *reinterpret_cast<const uint32_t *>(ap + r * 16 + c);
-                }
+                int r = wm + i * 16 + lane % 16, c = (lane / 16) * 8;
+                uint32_t addr = __cvta_generic_to_shared(ap + r * 16 + c);
+                LDMATRIX_X4(ra[i][0], ra[i][1], ra[i][2], ra[i][3], addr);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Shared Loads(普通共享读, 百万条) | 268.435 | 134.218 | A 改用矩阵加载, 不再算作普通共享读 |
| Local Sectors(局部内存读写扇区) | 185477988 | 16952824 | 局部内存扇区数下降 |
| Short Scoreboard(短依赖等待) | 3.366% | 22.370% | 短依赖在样本中的占比上升 |

每个 lane 提供一段 16 B 的首地址, 由 warp 协作装入片段. 节时 +6.151%, 但共享读冲突几乎没变.

## 2. 贪心优化

**当前瓶颈** 普通共享读已减少, 但共享读冲突仍有 536.911 百万次, 短依赖占 PC 样本的 22.370%. 检查 B 的行距和片段加载.

该批次只有 2 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. B 行尾填充 8 个 half

**观察** 共享读冲突为 536.911 百万次, 远多于写冲突的 1.644 百万次. B 的行跨度是 256 B.

**分析** 按 32 个 4 B bank 计算, 相邻行相差 64 个 bank, 同列落在相同 bank. 跨行装配 B 可能因此串行化.

**策略** 在[本版计算循环](../ldmatrix_a.cu#L29)把 B 的共享行距改成 136 个 half, 使相邻行错开 4 个 bank. 每 CTA 多用 512 B, 还需检查写入冲突.

基线 `ldmatrix_a` / A `pad_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 536.911 | 134.25 |
| Short Scoreboard(短依赖等待) | 22.370% | 9.908% |
| HMMA FP16(稠密路径持续峰值, elapsed) | 68.069% | 84.18% |
| Shared Store Bank Conflicts(共享内存写冲突, 百万次) | 1.644 | 1.94 |
| Dynamic Shared Memory(动态共享内存, KiB/CTA) | 16 | 16.5 |

### B. 保持行距 128, 仅替换 B 的加载

**观察** A 已用矩阵加载, 仍有 134.218 百万条普通共享读, 每调度器每活跃周期仅 0.233 个可发射 warp.

**分析** 手动拼装一个 B 寄存器要沿 K 读两个 half 再移位合并. 转置片段加载可合并这组操作, 但没有消除同列的 bank 重合.

**策略** 在[本版计算循环](../ldmatrix_a.cu#L63)用 ldmatrix.x2.trans 装入 B, 保持原共享布局. 复查冲突和寄存器压力是否抵消指令节省.

基线 `ldmatrix_a` / B `q02_ld_b`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Shared Loads(普通共享读, 百万条) | 134.218 | 0 |
| Shared Load Bank Conflicts(共享内存读冲突, 百万次) | 536.911 | 604.004 |
| Registers per Thread(寄存器/线程) | 64 | 89 |
| Achieved Occupancy(实测活跃 warp 占比) | 48.046% | 24.622% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | ldmatrix_a | 8437.9 | 1.000x | - | 本版 |
| A | [pad_b](../pad_b.cu) | 6840.2 | 1.234x | +18.939% | 复测通过 |
| B | [q02_ld_b](../../experiments/src/controls/q02_ld_b.cu) | 8898.6 | 0.948x | -5.467% | 有回退 |

**选择** A 让读冲突减少约四分之三. B 消除了普通共享读, 但冲突和寄存器用量上升, 两组输入都变慢. 原始顺序下一版为 `pad_b`. `pad_b` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 ldmatrix_a 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17408 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 4.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 9114272.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1664149571.8093388 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 15167511.846153846 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 15191324.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 14711211.67948718 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 14713836.141025642 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 14549257.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 15142196.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 68.06944158083958 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 88.98075683227945 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 88.98075683227945 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 91.72432466950505 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 50.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 48.04550863354091 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 30.749125525466184 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 31.685458879080738 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 30.391027446145646 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 7.684498682733703 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.2333659170055412 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.2436916195692298 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.42251984698522277 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.10565045091446044 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 10.565045091446045 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1554221.9487179487 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 484917248.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 0.4707433846112012 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.45666297121748556 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 4.795229807153979 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 17.96176881024453 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 17.424514037478104 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.4793797534117414 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.002855153204616838 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 4.795229807153979 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 0.47359853781581807 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 17.542061289165854 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 17.017360395209895 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 17.499297359527365 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 7.8910223196510865 % |
| `dram__bytes_read.sum`(显存读取总量) | 3463362048.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 7.7322133393370835 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 379993272967.93427 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 71132672.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.1588089803140008 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 108230064.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2222896.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 4.8270165744910125 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 50.947838924901035 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.01031830906867981 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 80.59978082620319 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 16777216.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 4210688.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 32768.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 184549376.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 134217728.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 16777216.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 27698.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268407758.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 4193932.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16777216.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 16.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 12.311907476424828 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 16.29302400410548 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 2.3763022859474385 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 9.763611787904482 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 14.814332693705632 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 14.822619166199045 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.09794537667673575 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.208099570111075 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.026249032947991247 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.007116870521437017 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.023039764198654156 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.024554533092778646 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 4.7430034708185824e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 560399 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 96490 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 125359 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 18681 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 74925 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 114598 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 111803 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 810 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 9184 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 49 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 225 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 170 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 7900 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 205 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/ldmatrix_a.md)
