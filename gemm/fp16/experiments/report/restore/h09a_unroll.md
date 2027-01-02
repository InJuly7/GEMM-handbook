# h09a_unroll / 展开专职生产者的三级循环

[源码](../../src/restore/h09a_unroll.cu) / [思路来源](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/kernel/humming_ws.cuh#L137) / [实验索引](README.md)

H20-3e, FP16 4096x8192x8192. 均匀随机 4040.5 us, 136.06 TFLOP/s, 最大相对 L2 误差 0.003318, 整数逐项相等. 直接基线 [h09_roles](h09_roles.md).

只展开生产者完整三级循环，消费者保持展开.

### h09_roles -> h09a_unroll

主测收益不足. 配对加速比 1.0027x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| reg | uniform | 4043.893 / 4039.744 | 4059.264 / 4041.419 | +0.10260% / +0.43961% | +0.27111% | 0.44650% | 1.00000% |
| reg | integer | 4021.483 / 4021.547 | 4021.707 / 4021.696 | -0.00159% / +0.00027% | -0.00066% | 0.01432% | - |

| [指标口径](../../../mainline/report/metrics.md) | h09_roles | h09a_unroll |
|---|---:|---:|
| 动态 warp 指令 M | 222.861 | 219.69 |
| 寄存器/线程 | 128 | 128 |
| 活跃 warp 占比 % | 24.871 | 24.87 |
| 动态共享 KiB/CTA | 62 | 62 |
| HMMA FP16 峰值比 % | 0 | 0 |
| HGMMA FP16 峰值比 % | 95.338 | 95.33 |
| 共享读冲突 M | 0.004448 | 0.004654 |
| 共享写冲突 M | 3.2e-05 | 0 |
| LDGSTS 经 L1 M | 0 | 0 |
| LDGSTS 绕 L1 M | 0 | 0 |
| DRAM 读 GB | 1.909 | 1.909 |
| L2 命中 % | 69.07 | 68.779 |
| ALU 活跃 % | 4.959 | 4.974 |
| SM 活跃极差 % | 3.989 | 3.972 |
| 普通全局读 M | 0 | 0 |
| 普通全局写 M | 0 | 0 |
| 普通共享读 M | 0.066 | 0.066 |
| 普通共享写 M | 0.524 | 0.524 |
| TMA 读指令 | 1050624 | 1050624 |
| TMA 写指令 | 2048 | 2048 |
| TMA 归约指令 | 0 | 0 |
| local 读写扇区 | 0 | 0 |
| 全局原子及归约扇区 | 0 | 0 |
| 全局读扇区 M | 0 | 0 |
| 全局写扇区 M | 0 | 0 |
| 长依赖 PC % | 3.851 | 3.886 |
| 短依赖 PC % | 0.05 | 0.061 |
| 计算限流 PC % | 0.018 | 0.016 |
| 屏障 PC % | 82.787 | 82.752 |

后续实验 [h10_registers](h10_registers.md)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_h09a_unroll`, 采集 ID `h09a_unroll`, 计时 `reg`, NCU `ncu6/h09a_unroll.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` = 1024 FLOP/SM/周期.

目标函数静态 SASS 为 HGMMA ×32、SHFL ×64、USETMAXREG ×2、UTMACMDFLUSH ×1、UTMALDG ×9、UTMAPF ×2、UTMASTG ×1.

- 提取前源码 SHA-256 `ce8b6af8555178bc6da5b319e94e50401f5b06e2c70f49fe5b54e4013f932a22`
- 当前 .cu SHA-256 `24ccef4e6f6d8b9f9780b609f203b015146b20353fdea058f5234b35cdaeea65`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `8894175ec9deaacc0f8dd34c523ab32e7f903367b53b2f3b09b18984a62947c5`
- 提取前后目标指令编码 SHA-256 均为 `811beb4c125a4b9f862f358512eb7d9da494157331d881fe77bc656ba4aee0f6`
- 改写前模板版目标指令编码 SHA-256 `9ad15b3caf67a2adfdd8a3f6dd47b1b2b9c0757f3689c845a3b252ad30d92c53`

<details>
<summary>展开查看本版 h09a_unroll 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 156 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 156 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 128 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 64512 byte/block |
| `launch__thread_count`(启动线程总数) | 39936 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4391008.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1644296912.5621946 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7220120.897435897 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7246256.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6993276.692307692 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6993453.166666667 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6917768.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7203929.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 95.33026535193858 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 24.042945299783053 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 24.042945299783053 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 24.822211239260003 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.8702743112415 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.91697555919456 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.160526896595837 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.825612521081919 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.9795222400990995 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.12632285985626393 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.18068568649512895 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.4027395900730578 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.10607320732461312 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 10.60732073246131 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 704135.1153846154 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 219690156.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 26.16985303610964 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.004901017801178 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 0.9733532588940419 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.135648597735127 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 0.21047670432324683 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 0.20386902037633686 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 4.235693717406364 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.813420490134704 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.135648597735127 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 1.0289293513920814 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.3870814364409576 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.605013597084966 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.832566337984645 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.50751206435335 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.17855840600661 % |
| `dram__bytes_read.sum`(显存读取总量) | 1908766208.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 8.845451061513254 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 434698868232.5334 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 71881472.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3331073444933573 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 59648944.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2246296.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 68.77940209445353 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17367040.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 65536.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 0.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 0.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 0.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 0.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.44729978232328 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.020339444228507832 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9983996552250047 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 31.067315192877913 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.006406088715908009 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.027879414025956933 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.18829622592378445 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 2.225620359899516 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.14563886238181661 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 4.308650460938752e-05 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.20960481405360454 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.10161100492583483 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 266391 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 10353 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 163 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 7191 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 220445 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 43 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 160 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1362 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1014 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 1528 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 7221 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 15698 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 718 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
