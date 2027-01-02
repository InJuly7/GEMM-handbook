# s00a_store / 写回按 warpgroup 同步, 各写 64 行

[源码](../../src/restore/s00a_store.cu) / [思路来源](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/epilogue/pipeline.cuh#L33) / [实验索引](README.md)

H20-3e, FP16 4096x8192x8192. 均匀随机 4049.3 us, 135.76 TFLOP/s, 最大相对 L2 误差 0.003318, 整数逐项相等. 直接基线 [s00_ss](s00_ss.md).

每组独占不同行，写回屏障缩到 128 线程，跨组复用前仍需 CTA 同步.

### s00_ss -> s00a_store

主测收益不足. 配对加速比 0.9992x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| restore | uniform | 4046.070 / 4050.699 | 4046.453 / 4047.936 | -0.11441% / -0.03665% | -0.07553% | 1.05709% | 2.11418% |
| restore | integer | 4025.995 / 4030.389 | 4026.112 / 4030.656 | -0.10914% / -0.11286% | -0.11100% | 0.76401% | - |

| [指标口径](../../../mainline/report/metrics.md) | s00_ss | s00a_store |
|---|---:|---:|
| 屏障 PC % | 88.205 | 87.458 |
| 普通全局写 M | 0.131 | 0.131 |
| 动态 warp 指令 M | 281.113 | 263.321 |
| 活跃 warp 占比 % | 24.857 | 24.859 |
| 寄存器/线程 | 114 | 72 |
| 动态共享 KiB/CTA | 49 | 49 |
| HMMA FP16 峰值比 % | 0 | 0 |
| HGMMA FP16 峰值比 % | 95.325 | 95.268 |
| 共享读冲突 M | 0 | 2.6e-05 |
| 共享写冲突 M | 0.167 | 0.212 |
| LDGSTS 经 L1 M | 0 | 0 |
| LDGSTS 绕 L1 M | 16.779 | 16.779 |
| DRAM 读 GB | 1.881 | 1.881 |
| L2 命中 % | 63.248 | 62.557 |
| ALU 活跃 % | 6.363 | 5.549 |
| SM 活跃极差 % | 4.422 | 4.413 |
| 普通全局读 M | 0 | 0 |
| 普通共享读 M | 0.197 | 0.197 |
| 普通共享写 M | 0.524 | 0.524 |
| TMA 读指令 | 0 | 0 |
| TMA 写指令 | 0 | 0 |
| TMA 归约指令 | 0 | 0 |
| local 读写扇区 | 0 | 0 |
| 全局原子及归约扇区 | 0 | 0 |
| 全局读扇区 M | 268.452 | 268.452 |
| 全局写扇区 M | 2.097 | 2.097 |
| 长依赖 PC % | 3.779 | 4.023 |
| 短依赖 PC % | 0.102 | 0.096 |
| 计算限流 PC % | 0.077 | 0.245 |

后续实验 [s01_permute](s01_permute.md)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_s00a_store`, 采集 ID `s00a_store`, 计时 `restore`, NCU `ncu2/s00a_store.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` = 1024 FLOP/SM/周期.

目标函数静态 SASS 为 HGMMA ×16、LDGDEPBAR ×7、LDGSTS ×21、SHFL ×32、STG ×8.

- 提取前源码 SHA-256 `8918fc174ce8fec5dc35f32160bc1d7cb928991a4804a4e41de36d5e6b11e959`
- 当前 .cu SHA-256 `ca14f16fcaf474c6cb3d8192a1058927224555ad36f7ec4bfe33ec15f517aaa9`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `9b0b30074fdae65ce1533efcd7f1def7bc944d202d831009df7d9d29b4033155`
- 提取前后目标指令编码 SHA-256 均为 `eb8f1f97e601c65f8bf83b38b1c7e509c8fa13a01a38936db6e27bf98e488364`
- 改写前模板版目标指令编码 SHA-256 `cfec4dc7708468bd1d7c012b137b8a1e0a30d0eb1b773115ea42bef41c814537`

<details>
<summary>展开查看本版 s00a_store 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 156 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 156 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 0.6666666666666666 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 72 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 51200 byte/block |
| `launch__thread_count`(启动线程总数) | 39936 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 3.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4397536.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1642927708.5144372 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7224833.743589744 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7236296.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6981211.692307692 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6982263.256410256 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6894989.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7213342.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 95.26808027054378 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 26.68679420521205 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 26.68679420521205 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 27.6139188972915 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 37.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 24.858838045532053 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 15.909656349140514 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 16.183124275106934 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 15.795756182459199 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.9791101601472048 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.14939360629542614 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.15581120412070412 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.4834976824262188 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.12089320061315048 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 12.089320061315048 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 843977.0256410256 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 263320832.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 2.4648814646527057 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 2.382124197296762 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 5.7419042661675785 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 6.4501427714642245 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 6.233582179209829 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 3.1367435495448985 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 3.8379591318099795 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 5.7419042661675785 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 3.265103956612526 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.64444606817611 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.817020067635944 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.491525518770167 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 9.01299525944368 % |
| `dram__bytes_read.sum`(显存读取总量) | 1880799232.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 8.702887736454484 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 427693879481.60065 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 67017984.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.31010752298919636 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 58774976.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2094312.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计, LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 62.556879797542564 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 17498112.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 196608.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 524288.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 268451840.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 268451840.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 16779264.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.3271817881736312 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.033691242299164585 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9573763088913775 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 28.7975596577393 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.07603682532053521 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.24853210942280268 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.007032254948008917 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.2377004351477096 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.01589771735055412 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.1559837063416786 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.0025108794522662133 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.01232296585231288 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 265928 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 10699 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 254 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 7768 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 232574 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 651 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 1970 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 56 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1932 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 1263 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 32 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 113 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 8152 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 146 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
