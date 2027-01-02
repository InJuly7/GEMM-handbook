# MXFP4 / mixed / bits 直接构造 E4M3 编码

**4060.49 us / 耗时为基线 scalar 的 75.324% / 加速 1.328x** 省去逐元素浮点转换后, 整数 ALU 活跃达到 87.09%.

[主线路线](README.md) / [上一版 scalar](scalar.md) / [本版源码](../bits.cu#L26) / [下一版 prmt](prmt.md)

## 1. 当前 Kernel 性能

H20-3e, 78 SM. 本页采用历史 `mixed` 整核计时, M=4096, N=K=8192. CUDA Event 只计 `humming`, 包含解码、乘加和输出, 排除预排、JIT 和校验. `unit` 和 `mixed` 均与上游逐位一致. 对 FP32 参考, unit 误差为 0, mixed 相对 L2 为 0.00188028, 最大绝对误差 1.68178.

**计算定义** 历史 Humming 整核 计算 `out = a @ B.T`. B 为 E2M1 乘 G32 尺度, 在寄存器内解码为 E4M3, QGMMA 做 FP32 累加, 输出时补偿尺度并转成 FP16.

| 源码符号 | 角色 | Shape | dtype | 布局与含义 |
|---|---|---|---|---|
| `a` | 输入 | [4096,8192] | FP8 E4M3 | 行主序, `input_scale` 为 [4096,1] FP32 全 1 |
| `layer.weight` | 输入 | 逻辑 [8192,8192], 物理 [256,32768] | E2M1 / int32 | 离线重排, 每字 8 个权重 |
| `layer.weight_scale` | 输入 | 逻辑 [8192,256], 物理 [256,8192] | E8M0 | 沿 K 每 32 个权重共享, 预处理后存指数 e |
| `layer.weight_scale_2` | 输入 | [1] | FP32 | 张量尺度 |
| `out` | 输出 | [4096,8192] | FP16 | 行主序, 计时前后全量验证 |

**执行分工** [调度循环](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/kernel/humming_ws.cuh#L77)让 78 个常驻 CTA 领取输出块. 线程 256-383 负责加载, 0-255 分成两个 warpgroup, 沿 N 各负责 128 列. 每个计算线程每次调用 [decode](../bits.cu#L11) 读取 4 个权重字 `q` 和 1 个指数打包字 `s`, 写 8 个寄存器 `r`. 每 4 个寄存器交换中间两个, 供 WGMMA RS 使用.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 78 / 384 | 寄存器/线程 | 168 |
| CTA Tile | 88x256x128 | SMEM/CTA | 158 KiB, 另有驱动保留 1 KiB |
| WarpShape / Warpgroup Tile | 88x32x128 / 88x128x128 | 实测 Occupancy | 18.75% |
| Pipeline Stages | 4 | 单条 QGMMA | 64x88x32, B 在寄存器端 |

| 指标 | 基线 scalar | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 5388.65 | 4060.49 | - | - |
| 有效计算吞吐 (TFLOP/s) | 102.02 | 135.39 | 316.29 | 42.81% |
| DRAM 读写带宽 (GB/s) | 122.27 | 151.81 | 4814.30 | 3.15% |

耗时为历史 14 个批均值的中位数, 加速比按两序平均节时 G 换算. 吞吐按无 profiler 计时计算, DRAM 带宽取同次 NCU 的读写速率之和. [设备属性和峰值口径](../../README.md#指标定义)以 1.98 GHz 和稠密 FP8 估算. NCU 的 FP8 路径持续峰值占比为 47.63% (elapsed), 与有效吞吐占标称峰值的分母不同.

**Roofline** 2MNK = 549755813888 FLOP. 冷缓存下各输入读一次, 输出写一次, 含尺度共 136331268 B, 算术强度 4032.50 FLOP/B. 计算下界 1738.12 us, 访存下界 28.32 us. 理想下界取 1738.12 us. 实测 DRAM 流量 646.88 MiB, 约为最低量的 4.98 倍. 模型未计解码、尾块和同步.

### 独立解码对照

单独编译时，[公共驱动](../../benchmark.hpp#L27) 调用 [transform_b](../bits.cu#L53) 只测片段读写和解码. Grid / Block 为 8192 / 256, 无共享暂存. 每线程处理一个片段, 从 `q[2097152,4]` 读 4 个 uint32, 从 `scales[2097152,4]` 读 4 个展开的 uint8 指数, 向 `out[2,2097152]` 各行写 1 个 uint4. 全部 67108864 个 FP8 字节与参考一致.

mixed 耗时 **66.07 us**, 吞吐 1015.65 G 元素/s. 每线程 43 个寄存器, Occupancy 56.09%. 逻辑流量为 32 + 8 + 64 MiB, 理想访存下界 22.65 us. NCU 实测 DRAM 1219.11 GB/s, 占峰值 25.32%. 完整 GEMM 直接消费寄存器, 两种时间不能相减.

### 本版改了什么

[本版幅值计算](../bits.cu#L26) 相对 [scalar](../scalar.cu#L26) 只改一项. 非零结果在 e=1..12 范围内均可表示为正规 E4M3. 当 m>=2 时, 指数域为 `e+(m>>1)`, 尾数域为 `(m&1)<<2`, 合成字节 8e+4m. 0 单独返回 0, 0.5 返回 8e.

```diff
  const unsigned m = (w >> (16 * h + 4 * j)) & 7u;
- const float mag = m < 2 ? 0.5f * m : __uint_as_float(((m >> 1) + 126u) << 23 | ((m & 1u) << 22));
- const float scale = __uint_as_float((121u + e) << 23);
- const unsigned byte = __nv_cvt_float_to_fp8(mag * scale, __NV_SATFINITE, __NV_E4M3);
+ const unsigned byte = m == 0 ? 0u : 8 * e + (m == 1 ? 0u : 4 * m);
```

| 关键变化 | scalar | bits | 与代码的关系 |
|---|---:|---:|---|
| 静态 F2FP (条) | 588 | 44 | 去掉逐元素转换, 输出仍需转换 |
| ALU 活跃 | 71.68% | 87.09% | 整数选择与位运算增多 |
| 独立解码寄存器/线程 | 32 | 43 | 独立版 Occupancy 从 93.54% 降到 56.09% |
| Tensor 活跃 | 38.97% | 47.63% | 两版静态 QGMMA 同为 32 条, 主要变化在供数 |

历史 JIT `kernel.cu:27` 映射到[幅值编码](../bits.cu#L26). 85559 个映射样本中有 18417 个 math_pipe_throttle, 与整数管线压力上升一致.

## 2. 贪心优化

### A. PRMT 四路查表

**观察** ALU 活跃 87.09%, math_pipe_throttle 占 PC 样本 13.23%, 动态指令仍有 1240.74 M 条.

**分析** 每个 32 位权重字需做 8 次幅值选择和拼接. 一个指数覆盖这 8 个权重, 可共用一次建表成本.

**策略** 在[幅值计算](../bits.cu#L26)这一步, 按 e 生成两张各 4 字节的表. 以三位幅值为选择器, 用两次 PRMT 生成 8 个结果, 再并入符号. 需核对建表依赖与寄存器代价.

基线 `bits` / A [prmt](../prmt.cu). 下表为 mixed 整核, 静态指令取自对应的 SASS.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Tensor Active(矩阵管线活跃, elapsed) | 47.63% | 93.92% |
| ALU Active(整数管线活跃, elapsed) | 87.09% | 19.63% |
| Instructions Executed(动态 warp 指令, 百万条) | 1240.74 | 199.98 |
| Math Pipe Throttle(算术管线限流样本占比) | 13.23% | 0.15% |
| Barrier(屏障等待样本占比) | 0.85% | 53.02% |
| Registers per Thread(每线程寄存器) | 168 | 168 |
| TMA Loads(TMA 读指令) | 288768 | 288768 |
| PRMT(静态字节置换, 条) | 0 | 136 |
| SHF(静态移位, 条) | 1012 | 128 |

### 单项结果

| 方向 | 技术 | mixed 整核耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| 基线 | [bits](../bits.cu) | 4060.49 | 1.000x | - | 本版 |
| A | [prmt](../prmt.cu) | 2072.37 | 1.959x | +48.966% | [进入主线](prmt.md) |

**选择** prmt 使整核动态指令减少 83.88%, TMA 读指令数不变. 算术管线限流的 PC 样本占比降至 0.15%. 独立复测使用种子 1733. 换输入后 mixed 整核 G 为 49.1645%, 加速 1.967x. 本轮只实测了这一个直接候选.

[验证口径](../../README.md#验证口径)

## 3. NCU 详细指标

历史 mixed 第 6 次匹配启动, 每个范围单独采集. [独立解码复现](../../README.md#复现)

<details>
<summary>bits / 完整 GEMM / KDA 123 项, 118 项有效, 5 项缺失</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 78 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 384 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 78 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 384 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 1.0 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 168 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 162816 byte/block |
| `launch__thread_count`(启动线程总数) | 29952 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 1.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 5.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 4468096.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1632889507.504556 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 7295907.076923077 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 7326169.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 6997892.705128205 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 6996097.846153846 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 6878391.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 7274395.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 87.0861351852575 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 9.190614832110859 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 9.190614832110859 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 9.58446740874774 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 18.75 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 18.749941038560486 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 11.999962264678711 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 12.477309197153332 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 11.798066552968121 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 3.0001126767775994 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.952888311902819 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 1.0212210019686312 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.2736785274469633 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.5682816252425998 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 56.82816252425999 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 3976719.362179487 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 1240736441.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.90525968923323 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 9.377905786498946 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 8.99254140473899 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 90.8181051740579 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 1.365199859250477 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 1.309099978134562 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 0.9320521737289625 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.9947087133730257 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 90.8181051740579 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 9.377921179695276 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.10996899458414577 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 12.41795243103577 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 11.90766402867198 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 12.35103449782466 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 3.089074027439678 % |
| `dram__bytes_read.sum`(显存读取总量) | 612154880.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 2.7878391486424725 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 137005758157.38963 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 66145280.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.3012348787972057 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 19129840.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2067040.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 42.0678490990991 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 66.57389527433814 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 42.0678490990991 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 12032.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 12982528.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 6292736.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 529408.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 28416.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 11954.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 16462.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 0.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 13536.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 0.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 0.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 1.6970481882315769 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.05895635003672663 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.8209189004076731 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.04680849169647838 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.6933007555365726 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 1.5984642389522037e-05 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.6785606924105094 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.011915450360412382 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.045980653571237574 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 6.035042717326728e-06 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.1358356647164898 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 1.4381584167732123e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 266480 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 85698 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 3053 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 41355 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 2269 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 35254 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 34027 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 2255 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 6815 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 50796 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 590 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 1 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

<details>
<summary>bits / 独立解码 / KDA 123 项, 118 项有效, 5 项缺失</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 8192 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 8192 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 21.005128205128205 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 43 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 1024 byte/block |
| `launch__thread_count`(启动线程总数) | 2097152 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 5.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 69536.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1843486347.599325 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 128188.66666666667 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 128392.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 122902.46474358975 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 123041.06410256411 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 121732.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 124139.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 91.76218226420272 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 24.81802810821182 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 18.899361540764755 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 23.797308444970895 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 62.5 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 56.08659952800831 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 35.89542369792532 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 36.51595532573396 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 35.24938630557257 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 8.976696238358075 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 3.097680516880581 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 3.2778431322795076 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 2.4788022093520374 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.6204257915692944 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 62.04257915692944 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 76248.61538461539 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 23789568.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 11.950148392193016 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 11.47027278302534 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 95.60118713754413 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 3.4143281120551467 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 3.2772207951500967 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 8.242776567297785 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 95.60118713754413 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 12.462297609001288 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 0.0 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 0.0 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 24.81802810821182 % |
| `dram__bytes_read.sum`(显存读取总量) | 41953024.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 12.282278276093631 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 603328117809.48 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 42818816.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 12.53574983211819 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 1311032.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 1338088.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 61.704234126368384 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`(L1/TEX 全局读扇区命中率) | 0.0 % |
| `l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct`(L1/TEX 全局写扇区命中率) | 0.0 % |
| `smsp__sass_inst_executed_op_global_ld.sum`(全局内存读指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_global_st.sum`(全局内存写指令总数) | 131072.0 inst |
| `smsp__sass_inst_executed_op_local_ld.sum`(局部内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_local_st.sum`(局部内存写指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared.sum`(共享内存指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_ld.sum`(共享内存读指令总数) | 0.0 inst |
| `smsp__sass_inst_executed_op_shared_st.sum`(共享内存写指令总数) | 0.0 inst |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读扇区总数) | 1310720.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`(L1/TEX 全局读查找命中的扇区数) | 0.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum`(L1/TEX 全局读查找未命中的扇区数) | 1310720.0 sector |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写扇区总数) | 2097152.0 sector |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`(L1/TEX 全局读请求总数) | 131072.0 request |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum`(L1/TEX 全局写请求总数) | 131072.0 request |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`(全局写每扇区平均数据量) | 32.0 byte/sector |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 4.273829137414893 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.17968944010612606 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.7827782256674701 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 3.872664180528596 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.0178000284146078 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 3.9477595333951507 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.022064111089347128 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.16102789423376815 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 0.11507239419972108 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.046826811284130104 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 4.203344348897757e-08 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 4691 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 1429 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 75 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 295 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 1166 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 1 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 1230 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 50 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 43 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 17 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 375 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 5 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
