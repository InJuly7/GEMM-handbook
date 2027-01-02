# s03_raster / M 方向分组改为 8

[源码](../../src/restore/s03_raster.cu) / [思路来源](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/scheduler.cuh#L238) / [实验索引](README.md)

H20-3e, FP16 4096x8192x8192. 均匀随机 3926.9 us, 140.00 TFLOP/s, 最大相对 L2 误差 0.003304, 整数逐项相等. 直接基线 [s02_stream](s02_stream.md).

每八个 M 块成组，提高 B 复用.

### s02_stream -> s03_raster

主测收益不足. 配对加速比 1.0006x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| restore | uniform | 3929.600 / 3926.901 | 3929.312 / 3926.997 | +0.06868% / +0.05892% | +0.06380% | 3.30401% | 6.60801% |
| restore | integer | 3910.656 / 3906.763 | 3910.560 / 3907.253 | +0.09955% / +0.08457% | +0.09206% | 1.88240% | - |

| [指标口径](../../../mainline/report/metrics.md) | s02_stream | s03_raster |
|---|---:|---:|
| L2 命中 % | 65.146 | 82.984 |
| DRAM 读 GB | 1.877 | 0.83 |
| 动态 warp 指令 M | 329.26 | 329.277 |
| 活跃 warp 占比 % | 24.99 | 24.987 |
| 寄存器/线程 | 128 | 128 |
| 动态共享 KiB/CTA | 49 | 49 |
| HMMA FP16 峰值比 % | 0 | 0 |
| HGMMA FP16 峰值比 % | 98.08 | 98.28 |
| 共享读冲突 M | 0.056 | 0.052 |
| 共享写冲突 M | 0.039 | 0.103 |
| LDGSTS 经 L1 M | 0 | 0 |
| LDGSTS 绕 L1 M | 16.779 | 16.779 |
| ALU 活跃 % | 9.456 | 9.475 |
| SM 活跃极差 % | 0.458 | 0.669 |
| 普通全局读 M | 0.021 | 0.035 |
| 普通全局写 M | 0.131 | 0.131 |
| 普通共享读 M | 0.211 | 0.211 |
| 普通共享写 M | 0.564 | 0.564 |
| TMA 读指令 | 0 | 0 |
| TMA 写指令 | 0 | 0 |
| TMA 归约指令 | 0 | 0 |
| local 读写扇区 | 0 | 0 |
| 全局原子及归约扇区 | 635190 | 635190 |
| 全局读扇区 M | 268.454 | 268.453 |
| 全局写扇区 M | 2.097 | 2.097 |
| 长依赖 PC % | 0.559 | 0.509 |
| 短依赖 PC % | 0.162 | 0.188 |
| 计算限流 PC % | 0.469 | 0.481 |
| 屏障 PC % | 87.188 | 87.222 |

后续实验 [s04_wait](s04_wait.md)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_s03_raster`, 采集 ID `s03_raster`, 计时 `restore`, NCU `ncu2/s03_raster.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` = 1024 FLOP/SM/周期.

目标函数静态 SASS 为 ATOM ×32、ATOMG ×1、ATOMS ×32、HGMMA ×20、LDG ×1、LDGDEPBAR ×12、LDGSTS ×29、SHFL ×64、STG ×9.

- 提取前源码 SHA-256 `fbef506aa5ce66683fe91168bf6be19bf5001e5df0391bae24595512a7437f58`
- 当前 .cu SHA-256 `64a95643563ad707450312ba264f779f12879b7a93ed2594ea1cd649fae4f42d`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `0db354117b5b19fb2ead1d5b46a9b531275935f5b67bd767b6998eecff6ffc01`
- 提取前后目标指令编码 SHA-256 均为 `068c12dc906a8fc33e64f036ec54810e1aa25fb1de44ada3b2c2cd9cb533e6d4`
- 改写前模板版目标指令编码 SHA-256 `b19f22a40993b241fda5cfb317e1c618ee2176d9201744fb661d8d6b18da9b39`

<details>
<summary>展开查看本版 s03_raster 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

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
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 51200 byte/block |
| `launch__thread_count`(启动线程总数) | 39936 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 2.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4272096.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1639345795.4560513 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7003442.615384615 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7017175.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6980292.166666667 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6982679.115384615 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6953425.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7000251.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 98.27967170226341 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 27.49502037939129 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 27.49502037939129 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 27.576778805664905 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 25.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.987338794586652 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.991896828535458 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.037541486514623 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.891955246161661 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.998200033556379 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.2085154767114856 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.21438200067700125 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.6045673461852552 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1512039764943422 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 15.120397649434219 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1055374.9455128205 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 329276983.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.998552124732026 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 1.4471097752243802 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 1.442819447528703 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 9.503639546947754 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.45345385220603 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.434320934808245 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 3.1097031118782743 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.363927091675347 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 9.503639546947754 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 1.5379194574848467 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.64297834870967 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 24.569917925565854 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.571230100748036 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 4.261517827983111 % |
| `dram__bytes_read.sum`(显存读取总量) | 829841152.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 3.952585994982935 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 194246840894.96118 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 64859904.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.30893183300017596 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 25932536.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2026872.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 3.3187573999993126e-06 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 82.98427684294826 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0005245106196711508 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 35396.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131112.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17552672.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 211488.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 563968.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268453455.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268453455.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097193.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16779778.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131112.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 31.999465952568958 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.13470678409706072 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.04625048384867459 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.146665408238764 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 23.042169651781247 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0019840342729681043 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.12507302958667552 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.043849892934174815 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0003092258601892977 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.37813039672622895 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.27533003175176973 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.15040661660984228 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.002408741543096502 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.04363476674921911 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0001241604324910597 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 265871 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 1352 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 500 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 11394 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 231899 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 1280 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 481 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 1 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 3856 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1489 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 28 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 449 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 10017 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 2676 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 25 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 1 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
