# FP16 GEMM / 4096x8192x8192 均匀随机输入 / stage_b / CTA 共用 B

**22314.3 us / 耗时为基线的 91.11% / 加速 1.098x** 将 B 的重复读取转到共享内存, 全局请求更少, DRAM 读取量反而上升.

[场景路线](README.md) / [上一版](stage_a.md) / [下一版](vector_a.md) / [本版源码](../stage_b.cu) / [原始顺序](../../experiments/report/intermediate/README.md)

**计时核对** 上方为历史配对. 以 `stage_a` 为基线, 新输入[独立复测](../../experiments/report/mainline/validation.md)节时 +8.94259%, 通过.

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. 对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 0.013206 (上限 0.02), 整数逐项相等.

**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |
| `B` | 输入 | [8192, 8192] | FP16 | 行主序, 行跨度 N |
| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |

**[执行分工](../stage_b.cu#L10)** 8 个 warp 排成 2x4, 每个覆盖 64x32 个输出. 每 4 个 lane 平分一行的 32 列, 每线程计算相隔 8 行的 8 行, 每行连续 8 列. 每个 K32 分两片搬运, 每线程为 A 和 B 各复制 16 个标量. 整块同步后读共享内存做 half2 乘加.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 64x32x1 / 256x1x1 | 寄存器/线程 | 80 |
| CTA Tile | 128x128x32 | SMEM/CTA | 16 KiB, 另有驱动保留 1 KiB |
| Warp Tile | 64x32x32 | 实测 Occupancy | 36.336% |
| Pipeline Stages | 1 | 计算路径 | HFMA2 |

耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. 耗时占比为 1 - G, 加速比为 1 / (1 - G).

| 指标 | 基线 | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 24489.2 | 22314.3 | - | - |
| 有效计算吞吐 (TFLOP/s) | 22.45 | 24.64 | 79.07 | 31.16% |
| DRAM 读写带宽 (GB/s) | 42.22 | 148.76 | 4814.30 | 3.09% |

吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数](../../experiments/report/mainline/stage_b.md)估算, HFMA2 每 SM 每周期 512 FLOP, 标称 1.98 GHz. 显存位宽 6016 位, 3.201 GHz 双倍传输.

**Roofline** FMA 计 2 次, 2MNK = 549755813888 FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 268435456 B, 算术强度 2048 FLOP/B. 理想计算 6952.5 us, 访存 55.8 us, 下界 6952.5 us. 实际 DRAM 读写为最低量的 13.34 倍, 带宽仅占峰值 3.09%. 理想下界由计算决定, 实际还要检查取数和发射效率.

### 本版改了什么

[本版关键代码](../stage_b.cu#L18)相对基线 [stage_a](../stage_a.cu) 的差分节选.

```diff
-    half *sa = smem;
+    half *sa = smem, *sb = smem + 4096;
+    constexpr int LDB = 128;
+                sb[p * 2048 + x] = B[(k + p * 16 + x / 128) * N + col + x % 128];
-                b[j] = *reinterpret_cast<const half2 *>(&B[(k + t) * N + col + n]);
+                b[j] = *reinterpret_cast<const half2 *>(&sb[t * LDB + n]);
-constexpr int Smem = Stages * TileK * (BM + BN + -128) * sizeof(half);
+constexpr int Smem = Stages * TileK * (BM + BN + 0) * sizeof(half);
```

| 关键变化 | 基线 | 本版 | 与代码的关系 |
|---|---:|---:|---|
| Global Load Instructions(普通全局读, 百万条) | 603.98 | 134.218 | 相同 B 值在 CTA 内复用 |
| Shared Loads(普通共享读, 百万条) | 1073.742 | 1207.96 | B 改从共享内存读取 |
| DRAM Read(显存读取量, GB) | 1.02 | 3.511 | 实际显存读取增加, L2 命中率也下降 |

两块共享缓冲合计 16 KiB. 减少加载指令和长依赖等待后节时 +8.892%, 不能把收益归因于减少显存流量.

## 2. 贪心优化

**当前瓶颈** 每个线程仍逐个复制 half, 仅全局读与共享写就各有 134.218 百万条. 优先压缩搬运指令.

该批次只有 1 个与本版直接配对的单项, 其余方向缺同基线证据.

### A. A 改用 16 B 向量搬运

**观察** 普通全局读和共享写各 134.218 百万条, 源码中每条 A 拷贝只传 2 B.

**分析** A 的每个 K16 片段在行内连续, 可分给两个线程各取 8 个 half. 向量化能减少指令, 不一定减少访存扇区.

**策略** 在[本版计算循环](../stage_b.cu#L27)让两线程分担一行, 用一次 16 B 的读写搬 8 个元素. 要保证两端地址对齐, 并检查共享写冲突.

基线 `stage_b` / A `vector_a`

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Global Load Instructions(普通全局读, 百万条) | 134.218 | 75.497 |
| Shared Stores(普通共享写, 百万条) | 134.218 | 75.497 |
| Global Load Sectors(全局读, 百万扇区) | 268.435 | 268.435 |
| Shared Store Bank Conflicts(共享内存写冲突, 百万次) | 0.312 | 0.429 |
| Short Scoreboard(短依赖等待) | 11.080% | 33.830% |

### 单项结果

| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |
|---|---|---:|---:|---:|---|
| 基线 | stage_b | 22314.3 | 1.000x | - | 本版 |
| A | [vector_a](../vector_a.cu) | 20890.4 | 1.068x | +6.375% | 复测通过 |

**选择** A 减少全局读和共享写指令, 即便短依赖样本占比提高, 配对结果仍有净收益. 原始顺序下一版为 `vector_a`. `vector_a` 历史主测过线且整数保护组未见回退, 复测通过.

## 3. NCU 详细指标

<details>
<summary>展开查看本版 stage_b 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 17408 byte/block |
| `launch__thread_count`(启动线程总数) | 524288 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 7.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 24076160.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1827983777.206826 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 44010829.897435896 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 44085001.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 42752914.19871795 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 42761395.05128205 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 42246715.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 44017562.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 71.4213391926868 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 88.37881855589849 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 88.37881855589849 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 90.96113785191821 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 37.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 36.33615648329179 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 23.255140149306744 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 23.988638414855583 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 22.9752537966028 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 5.815166938503861 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 1.4951943335924476 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 1.5503353921541003 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.2805785136868906 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.5702582319768885 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 57.02582319768885 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 24380179.692307692 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 7606616064.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 35.71578087087751 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 34.701836319464505 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 17.560519887262537 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 44.40700771625242 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 43.14632567541363 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 2.5200732114705713 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.12648840166074865 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 17.560519887262537 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 68.9464944640784 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 0.06336700510383136 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 0.06156806278764139 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 0.06331168956580703 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 3.0269250362933526 % |
| `dram__bytes_read.sum`(显存读取总量) | 3510840064.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 2.967229800415636 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 145822260028.17725 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 70631680.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.05969523587771757 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 109713752.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2207240.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 2.347265229080663 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 49.72439396004604 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.021854788064956665 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 74.49306339934068 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 134217728.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 524288.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 1342177280.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 1207959552.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 134217728.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268435456.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 58666.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268376790.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 8391286.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 134217728.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 524288.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 8.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.8176309903135708 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 1.1201739834820053 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.2026345234597156 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.5979903496184854 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 1.432634833502696 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 1.1136382564785294 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0029644987809553268 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 1.621963384556387 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.04038895148610941 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.20368273594716652 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0018341399827272677 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.029974707064460752 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 9.202507064661474e-10 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 1628627 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 298464 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 180455 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 195561 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 95292 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 224808 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 173478 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 462 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 254263 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 32072 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 329 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 4935 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 161884 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 6619 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

[本场景实验记录与复现依据](../../experiments/report/mainline/stage_b.md)
