# c04_reuse / 终点单独打开共享内存复用

[源码](../../src/controls/c04_reuse.cu) / [思路来源](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/utils/storage.cuh#L257) / [实验索引](README.md)

H20-3e, FP16 4096x8192x8192. 均匀随机 3955.3 us, 138.99 TFLOP/s, 最大相对 L2 误差 0.003304, 整数逐项相等. 直接基线 [stream_k](../intermediate/stream_k.md).

只让写回缓冲与主循环共享空间，比较共享内存占用和吞吐.

### stream_k -> c04_reuse

主测收益不足. 配对加速比 1.0031x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 3968.245 / 3958.507 | 3969.504 / 3954.997 | +0.24540% / +0.36546% | +0.30543% | 0.01186% | 1.00000% |
| cp | integer | 3932.160 / 3931.520 | 3931.808 / 3931.968 | +0.01628% / -0.00407% | +0.00610% | 0.00679% | - |

| [指标口径](../../../mainline/report/metrics.md) | m08_stream | c04_reuse |
|---|---:|---:|
| 动态共享 KiB/CTA | 93 | 61 |
| 活跃 warp 占比 % | 12.496 | 12.495 |
| 动态 warp 指令 M | 318.4 | 318.399 |
| 寄存器/线程 | 144 | 144 |
| HMMA FP16 峰值比 % | 0 | 0 |
| HGMMA FP16 峰值比 % | 97.785 | 97.753 |
| 共享读冲突 M | 0.255 | 0 |
| 共享写冲突 M | 0.002125 | 0.003174 |
| LDGSTS 经 L1 M | 0 | 0 |
| LDGSTS 绕 L1 M | 20.974 | 20.974 |
| DRAM 读 GB | 1.904 | 1.905 |
| L2 命中 % | 68.1 | 68.965 |
| ALU 活跃 % | 9.217 | 9.214 |
| SM 活跃极差 % | 0.568 | 0.568 |
| 普通全局读 M | 0.043 | 0.053 |
| 普通全局写 M | 0.131 | 0.131 |
| 普通共享读 M | 0.211 | 0.211 |
| 普通共享写 M | 0.564 | 0.564 |
| TMA 读指令 | 0 | 0 |
| TMA 写指令 | 0 | 0 |
| TMA 归约指令 | 0 | 0 |
| local 读写扇区 | 0 | 0 |
| 全局原子及归约扇区 | 635035 | 635035 |
| 全局读扇区 M | 335.58 | 335.58 |
| 全局写扇区 M | 2.097 | 2.097 |
| 长依赖 PC % | 1.597 | 1.651 |
| 短依赖 PC % | 0.1 | 0.092 |
| 计算限流 PC % | 0.028 | 0.032 |
| 屏障 PC % | 82.953 | 82.928 |

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_c04_reuse`, 采集 ID `c04_reuse`, 计时 `cp`, NCU `ncu0/c04_reuse.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` = 1024 FLOP/SM/周期.

目标函数静态 SASS 为 ATOM ×64、ATOMG ×1、ATOMS ×64、HGMMA ×40、LDG ×1、LDGDEPBAR ×12、LDGSTS ×65、SHFL ×128、STG ×17.

- 提取前源码 SHA-256 `bca22dc7bdd324da5dafac1ea729b13f494253554b980d9dfd3fc1693757371f`
- 当前 .cu SHA-256 `741605be3899eac3f0943639c18fdbb6a7e099709591f9eccca7792ca2669055`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `c1858aa10dc40ec65fa1fe855129544b35844e0818a8a4bfd2b4d30060dbd1d3`
- 提取前后目标指令编码 SHA-256 均为 `a9ffc33e72a4b9457bf30db9e423074194cfb78cff276b361d8f8072f6e85c59`
- 改写前模板版目标指令编码 SHA-256 `27b1bf7889ba8ae5874c33c2843cc68eefe30420c3d15a2bac3d025d129b9f65`

<details>
<summary>展开查看本版 c04_reuse 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 156 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 128 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 156 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 128 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 0.6666666666666666 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 144 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 63488 byte/block |
| `launch__thread_count`(启动线程总数) | 19968 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 16.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4284224.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1643514348.3124635 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7041183.615384615 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7052315.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 7025879.445512821 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 7027593.602564103 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6999088.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7039098.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 97.75288909122473 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 26.26114623116559 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 26.26114623116559 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 26.311930231229656 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 18.75 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 12.49483876334216 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 7.996696808538983 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 8.010849685368738 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 7.944279814306571 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 1.9996776327463195 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.15064258309770578 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.151517686612156 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.5808585103430953 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1452549141983109 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 14.525491419831091 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 1020509.3878205129 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 318398929.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.99954922901138 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.56210294554615 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.557157894574696 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 9.231838470381609 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 5.6385876596001 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 5.627704762239475 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.561175969596085 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 4.5268791090963605 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 9.231838470381609 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 3.3864687270554756 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.485481088950127 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 24.438222272806183 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.439527414681713 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.387173078400876 % |
| `dram__bytes_read.sum`(显存读取总量) | 1904700160.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 9.046652746934205 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 444584634230.14294 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 71693824.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.340520331466669 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 59521880.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2240432.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 68.96470425841441 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 53411.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131092.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17552672.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 211488.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 563968.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 335579809.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 335579809.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097172.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 20973898.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131092.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 31.999732973737967 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 0.21892937598419032 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.012454141729537238 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.66885721216859 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 11.426520173418025 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0011496450686217896 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.003923613139312075 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.016014153996379323 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0006544840829332216 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.03593152601688234 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.1302118748771178 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.18409377491808296 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0018368888445839681 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.062445618587659506 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 7.243186658295771e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 267637 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 4419 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 246 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 12937 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 221945 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 85 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 315 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 17 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 703 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 3610 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 64 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 1244 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 19428 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 2553 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 58 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 3 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
