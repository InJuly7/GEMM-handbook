# c05_no_flat / 终点改回连续 N x K 权重

[源码](../../src/controls/c05_no_flat.cu) / [思路来源](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/memory/g2s_loader/loader_b.cuh#L200) / [实验索引](README.md)

H20-3e, FP16 4096x8192x8192. 均匀随机 4562.3 us, 120.50 TFLOP/s, 最大相对 L2 误差 0.003304, 整数逐项相等. 直接基线 [stream_k](../intermediate/stream_k.md).

把预排和读取同步恢复成连续 N×K，检查终点对 B 布局的依赖.

### stream_k -> c05_no_flat

有回退. 配对加速比 0.8699x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 3968.245 / 4563.915 | 3969.504 / 4561.195 | -15.01092% / -14.90592% | -14.95842% | 0.08264% | 1.00000% |
| cp | integer | 3932.160 / 4549.237 | 3931.808 / 4548.213 | -15.69308% / -15.67739% | -15.68524% | 0.10085% | - |

| [指标口径](../../../mainline/report/metrics.md) | m08_stream | c05_no_flat |
|---|---:|---:|
| 全局读扇区 M | 335.58 | 604.015 |
| DRAM 读 GB | 1.904 | 1.905 |
| 动态 warp 指令 M | 318.4 | 318.399 |
| 活跃 warp 占比 % | 12.496 | 12.495 |
| 寄存器/线程 | 144 | 144 |
| 动态共享 KiB/CTA | 93 | 93 |
| HMMA FP16 峰值比 % | 0 | 0 |
| HGMMA FP16 峰值比 % | 97.785 | 86.575 |
| 共享读冲突 M | 0.255 | 0.217 |
| 共享写冲突 M | 0.002125 | 0.018 |
| LDGSTS 经 L1 M | 0 | 0 |
| LDGSTS 绕 L1 M | 20.974 | 20.974 |
| L2 命中 % | 68.1 | 87.494 |
| ALU 活跃 % | 9.217 | 8.16 |
| SM 活跃极差 % | 0.568 | 0.984 |
| 普通全局读 M | 0.043 | 0.02 |
| 普通全局写 M | 0.131 | 0.131 |
| 普通共享读 M | 0.211 | 0.211 |
| 普通共享写 M | 0.564 | 0.564 |
| TMA 读指令 | 0 | 0 |
| TMA 写指令 | 0 | 0 |
| TMA 归约指令 | 0 | 0 |
| local 读写扇区 | 0 | 0 |
| 全局原子及归约扇区 | 635035 | 635035 |
| 全局写扇区 M | 2.097 | 2.097 |
| 长依赖 PC % | 1.597 | 38.418 |
| 短依赖 PC % | 0.1 | 0.156 |
| 计算限流 PC % | 0.028 | 0.097 |
| 屏障 PC % | 82.953 | 43.034 |

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_c05_no_flat`, 采集 ID `c05_no_flat`, 计时 `cp`, NCU `ncu0/c05_no_flat.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` = 1024 FLOP/SM/周期.

目标函数静态 SASS 为 ATOM ×64、ATOMG ×1、ATOMS ×64、HGMMA ×40、LDG ×1、LDGDEPBAR ×12、LDGSTS ×65、SHFL ×128、STG ×17.

- 提取前源码 SHA-256 `f79ebd3bf687daebc5a2ecdc1395fa374aae76db3f5ba7d19cd567de75fbf68c`
- 当前 .cu SHA-256 `d87f0021b394cf3eadc2dbf7af5642b7bef46645d26e466dc19f3c9f77735657`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `6317309f89477420064786ee5c5cd88520e5cca6bb302398bacdc6d21470daf0`
- 提取前后目标指令编码 SHA-256 均为 `c6e89084ee89483cfab22bd1fa6a8897843ff12218c21f99e11513783f410b1e`
- 改写前模板版目标指令编码 SHA-256 `e14c6f253b3ae36f094e3d4894cec73c97116054d5f13e1e65874afc8fed6968`

<details>
<summary>展开查看本版 c05_no_flat 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4840768.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1642368477.3223524 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7950324.769230769 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7961083.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 7917633.942307692 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 7921721.5 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 7881374.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7959728.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 86.57458166859728 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 92.45250006977622 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 68.07354847434898 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 92.786321922836 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 12.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.494833400115795 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.996693376074108 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.03472831000181 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.931650715062376 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 2.0025467260824033 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.14420971495956372 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.1457483395176587 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5152967600636962 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1288949254252858 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 12.88949254252858 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1020509.3557692308 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 318398919.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.999547570700138 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.272917353788664 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.264739968726193 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 8.189831559161698 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 5.002154761825056 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 4.984158266896925 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.3849485775379662 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.0159284401334565 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 8.189831559161698 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 3.004236637394847 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 21.721794973025784 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 21.64364541714932 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 21.644801312519192 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 8.30577851079388 % |
| `dram__bytes_read.sum`(显存读取总量) | 1904750080.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 8.006706563587569 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 393480968309.1608 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 71147520.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.29907194720631164 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 59523440.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2223360.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 87.4944466073091 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 19751.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131092.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17552672.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 211488.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 563968.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 604015255.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 604015255.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097172.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 20973958.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131092.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 31.999732973737967 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 5.938262968490264 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.019890800008347746 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.6767982499509712 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 6.699007116200869 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.001477808292479086 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.016309969400554538 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.03165274049021768 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.008755087966712287 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.1195840989161861 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.13101554660617473 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.15107864996370318 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.002489122768107025 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.054999095268444764 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 8.317280492048342e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 301731 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 115918 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 471 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 13022 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 129847 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 292 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 641 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 159 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 2317 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 2944 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 38 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 1108 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 19489 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 2591 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 34 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 6 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
