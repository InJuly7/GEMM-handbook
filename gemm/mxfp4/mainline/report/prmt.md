# MXFP4 / mixed / prmt PRMT 四路查表

**2072.37 us / 耗时为基线 bits 的 51.034% / 加速 1.959x** 一次查出四个幅值, Tensor 活跃达到 93.92%. 进一步精简尺度提取的收益未达门槛.

[主线路线](README.md) / [上一版 bits](bits.md) / [本版源码](../prmt.cu#L19)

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

**执行分工** [调度循环](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/kernel/humming_ws.cuh#L77)让 78 个常驻 CTA 领取输出块. 线程 256-383 负责加载, 0-255 分成两个 warpgroup, 沿 N 各负责 128 列. 每个计算线程每次调用 [decode](../prmt.cu#L11) 读取 4 个权重字 `q` 和 1 个指数打包字 `s`, 写 8 个寄存器 `r`. 每 4 个寄存器交换中间两个, 供 WGMMA RS 使用.

| 执行配置 | 本版 | 资源 | 本版 |
|---|---|---|---|
| Grid / Block | 78 / 384 | 寄存器/线程 | 168 |
| CTA Tile | 88x256x128 | SMEM/CTA | 158 KiB, 另有驱动保留 1 KiB |
| WarpShape / Warpgroup Tile | 88x32x128 / 88x128x128 | 实测 Occupancy | 18.75% |
| Pipeline Stages | 4 | 单条 QGMMA | 64x88x32, B 在寄存器端 |

| 指标 | 基线 bits | 本版 | 设备峰值估算 | 本版占峰值 |
|---|---:|---:|---:|---:|
| 耗时 (us) | 4060.49 | 2072.37 | - | - |
| 有效计算吞吐 (TFLOP/s) | 135.39 | 265.28 | 316.29 | 83.87% |
| DRAM 读写带宽 (GB/s) | 151.81 | 303.43 | 4814.30 | 6.30% |

耗时为历史 14 个批均值的中位数, 加速比按两序平均节时 G 换算. 吞吐按无 profiler 计时计算, DRAM 带宽取同次 NCU 的读写速率之和. [设备属性和峰值口径](../../README.md#指标定义)以 1.98 GHz 和稠密 FP8 估算. NCU 的 FP8 路径持续峰值占比为 93.92% (elapsed), 与有效吞吐占标称峰值的分母不同.

**Roofline** 2MNK = 549755813888 FLOP. 冷缓存下各输入读一次, 输出写一次, 含尺度共 136331268 B, 算术强度 4032.50 FLOP/B. 计算下界 1738.12 us, 访存下界 28.32 us. 理想下界取 1738.12 us. 实测 DRAM 流量 651.71 MiB, 约为最低量的 5.01 倍. 模型未计解码、尾块和同步.

### 独立解码对照

单独编译时，[公共驱动](../../benchmark.hpp#L27) 调用 [transform_b](../prmt.cu#L45) 只测片段读写和解码. Grid / Block 为 8192 / 256, 无共享暂存. 每线程处理一个片段, 从 `q[2097152,4]` 读 4 个 uint32, 从 `scales[2097152,4]` 读 4 个展开的 uint8 指数, 向 `out[2,2097152]` 各行写 1 个 uint4. 全部 67108864 个 FP8 字节与参考一致.

mixed 耗时 **30.13 us**, 吞吐 2227.46 G 元素/s. 每线程 26 个寄存器, Occupancy 76.84%. 逻辑流量为 32 + 8 + 64 MiB, 理想访存下界 22.65 us. NCU 实测 DRAM 3162.52 GB/s, 占峰值 65.69%. 完整 GEMM 直接消费寄存器, 两种时间不能相减.

### 本版改了什么

[本版幅值计算](../prmt.cu#L19) 相对 [bits](../bits.cu#L26) 只改一项. 按字节从低到高, lo 保存 [0, 8e, 8e+8, 8e+12], hi 保存 [8e+16, 8e+20, 8e+24, 8e+28]. 例如 e=6 时, 幅值 0.5 选 lo 的第 2 个字节 0x30. 掩码 0x77777777 让每个半字节只留下三位索引, 避免 PRMT 将最高位解释为符号扩展选择. 两次查表各取四个字节, 再合并符号.

```diff
- const unsigned m = (w >> (16 * h + 4 * j)) & 7u;
- const unsigned byte = m == 0 ? 0u : 8 * e + (m == 1 ? 0u : 4 * m);
- packed |= byte << (8 * j);
  // ...
- r[st_reg_R_c] = packed | (((h == 0) ? w << 4 : w) & 0x80808080u);
+ const unsigned lo = e * 0x08080800u + 0x0c080000u;
+ const unsigned hi = e * 0x08080808u + 0x1c181410u;
+ const unsigned sel = w & 0x77777777u;
  // ...
+ r[st_reg_R_c] = __byte_perm(lo, hi, sel) | ((w << 4) & 0x80808080u);
+ r[st_reg_R_c + 1] = __byte_perm(lo, hi, sel >> 16) | (w & 0x80808080u);
```

| 关键变化 | bits | prmt | 与代码的关系 |
|---|---:|---:|---|
| 静态 PRMT (条) | 0 | 136 | 独立片段路径只有 8 条, 整核含多处展开 |
| 动态指令 (百万条) | 1240.74 | 199.98 | 批量选择取代逐元素拼装 |
| barrier 样本占比 | 0.85% | 53.02% | 解码变短后等待占比上升, 不能据此推断绝对等待增加 |
| Tensor 活跃 | 47.63% | 93.92% | 两版静态 QGMMA 同为 32 条, 主要变化在供数 |

历史 JIT `kernel.cu:23` 对应[低半字查表](../prmt.cu#L23), 有 3282 个映射样本. 主要等待点移到 `wgmma.cuh:17` 的 WARPGROUP.DEPBAR, PC 偏移 0x55a0. 等待样本占比不能直接折算成可节省的时间.

## 2. 贪心优化

### A. DP4A 提取尺度

**观察** Tensor 活跃 93.92%, ALU 活跃 19.63%, 独立解码的 long_scoreboard 占 PC 样本 83.72%.

**分析** 取尺度仍要移位和掩码. Tensor 活跃度已接近上游的 93.95%, 减少位运算未必能缩短整核关键路径.

**策略** 在[指数提取](../prmt.cu#L15)这一步, 换成四路无符号字节点积. 目标位置系数为 1, 其他为 0. 预计移位减少, 代价是新增 IDP 指令.

基线 `prmt` / A `dp4a`. 下表为 mixed 整核, 静态指令取自对应的 SASS.

| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |
|---|---:|---:|
| Tensor Active(矩阵管线活跃, elapsed) | 93.92% | 93.84% |
| ALU Active(整数管线活跃, elapsed) | 19.63% | 16.42% |
| Instructions Executed(动态 warp 指令, 百万条) | 199.98 | 194.06 |
| Math Pipe Throttle(算术管线限流样本占比) | 0.15% | 0.11% |
| Barrier(屏障等待样本占比) | 53.02% | 53.91% |
| Registers per Thread(每线程寄存器) | 168 | 168 |
| TMA Loads(TMA 读指令) | 288768 | 288768 |
| SHF(静态移位, 条) | 128 | 77 |
| IDP(静态整数点积, 条) | 0 | 68 |

### 单项结果

| 方向 | 技术 | mixed 整核耗时 (us) | 相对本版加速比 | 节时 | 去向 |
|---|---|---:|---:|---:|---|
| 基线 | [prmt](../prmt.cu) | 2072.37 | 1.000x | - | 本版 |
| A | `dp4a` | 2066.53 | 1.003x | +0.274% | 实验对照 |

**选择** dp4a 在 mixed 整核中两序都略快, 但 G 仅 0.274%, 低于 1%. unit 整核一慢一快, 独立解码也未稳定提速. 保留 prmt 为终点. 独立复测使用种子 1733. 两批复测均未过线. 没有同基线的组合实测. 若后续定位到第二个可独立消融的解码限制, 再评估协同.

[验证口径](../../README.md#验证口径)

## 3. NCU 详细指标

历史 mixed 第 6 次匹配启动, 每个范围单独采集. [独立解码复现](../../README.md#复现)

<details>
<summary>prmt / 完整 GEMM / KDA 123 项, 118 项有效, 5 项缺失</summary>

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
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 2252128.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1642960620.082258 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 3700157.6153846155 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 3715157.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 3556730.076923077 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 3556577.6025641025 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 3499439.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 3692526.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 93.91730762515613 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 18.189478442661212 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 18.189478442661212 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 18.923792673879696 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 18.75 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 18.74988401771419 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 11.999925771337082 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 12.458619760765187 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 11.807138404550848 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 2.999708115650133 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.1930885885438723 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.21710334585412516 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 0.7208707947855647 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.1802207199492435 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 18.02207199492435 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 640958.2307692308 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 199978968.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 31.412298457305774 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 3.771148072113247 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 3.624813362940111 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 20.42580671213045 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 2.6854670028810794 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 2.581260796880676 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 1.817480448549766 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 1.9566786570781876 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 20.42580671213045 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 3.7711486128232043 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.2163185882965644 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 24.427193770150392 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 23.47932690628903 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 24.35355716343809 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 6.174451830513042 % |
| `dram__bytes_read.sum`(显存读取总量) | 617360640.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 5.578020983063443 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 274123246991.28998 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 66011392.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 0.5964308474495982 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 19292520.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 2062856.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 42.0678490990991 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 66.59663883301239 % |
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
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 5.1738722864052 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.2988528317694305 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 0.9408047598407155 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 8.892117488109234 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.021653905902335735 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.001551510640279452 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.07145522835654708 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.0712837005468859 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.07647519691571557 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 3.744170472081594e-05 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.05388772350805132 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 3.490158906935033e-05 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 135430 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 42482 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 2475 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 7581 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 71805 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 197 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 21 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 648 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 610 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 466 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 8228 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 559 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>

<details>
<summary>prmt / 独立解码 / KDA 123 项, 118 项有效, 5 项缺失</summary>

| 指标英文(中文) | 数值 |
|---|---:|
| `launch__grid_size`(网格中的 CTA 总数) | 8192 CTA |
| `launch__block_size`(每个 CTA 的线程数) | 256 thread/CTA |
| `launch__grid_dim_x`(网格 X 维 CTA 数) | 8192 CTA |
| `launch__grid_dim_y`(网格 Y 维 CTA 数) | 1 CTA |
| `launch__grid_dim_z`(网格 Z 维 CTA 数) | 1 CTA |
| `launch__block_dim_x`(线程块 X 维线程数, 原始单位标签为 block) | 256 block |
| `launch__waves_per_multiprocessor`(每个 SM 的调度波数) | 13.128205128205128 wave/SM |
| `launch__registers_per_thread`(每线程寄存器数) | 26 register/thread |
| `launch__shared_mem_per_block`(每个 CTA 的共享内存) | 1024 byte/block |
| `launch__thread_count`(启动线程总数) | 2097152 thread |
| `launch__occupancy_limit_blocks`(每个 SM 受硬件块数限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_registers`(每个 SM 受寄存器限制的驻留 CTA 上限) | 8.0 block |
| `launch__occupancy_limit_shared_mem`(每个 SM 受共享内存限制的驻留 CTA 上限) | 32.0 block |
| `launch__occupancy_limit_warps`(每个 SM 受 warp 数限制的驻留 CTA 上限) | 8.0 block |
| `device__attribute_multiprocessor_count`(设备的 SM 数) | 78 SM |
| `device__attribute_max_warps_per_multiprocessor`(每个 SM 的最大驻留 warp 数) | 64 warp/SM |
| `gpu__time_duration.sum`(本次 NCU 启动耗时) | 26464.0 ns |
| `sm__cycles_elapsed.avg.per_second`(SM 平均时钟频率) | 1849033423.2474499 hz |
| `sm__cycles_elapsed.avg`(SM 经过周期均值) | 48932.820512820515 cycle |
| `sm__cycles_elapsed.max`(SM 经过周期最大值) | 49089.0 cycle |
| `smsp__cycles_active.avg`(SM 子分区活跃周期均值) | 45796.9391025641 cycle |
| `sm__cycles_active.avg`(SM 活跃周期均值) | 44563.807692307695 cycle |
| `sm__cycles_active.min`(SM 活跃周期最小值) | 43552.0 cycle |
| `sm__cycles_active.max`(SM 活跃周期最大值) | 45305.0 cycle |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed`(SM 吞吐占持续峰值, elapsed) | 30.04852283088274 % |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`(内存系统吞吐占持续峰值, elapsed) | 64.42450182872999 % |
| `gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed`(内存访问吞吐占持续峰值, elapsed) | 49.44387335186538 % |
| `l1tex__throughput.avg.pct_of_peak_sustained_active`(L1/TEX 吞吐占持续峰值, active) | 65.42646858710515 % |
| `sm__maximum_warps_per_active_cycle_pct`(理论占用率) | 100.0 % |
| `sm__warps_active.avg.pct_of_peak_sustained_active`(实测占用率, 活跃 warp 数占上限) | 76.84452008025369 % |
| `sm__warps_active.avg.per_cycle_active`(每活跃周期 SM 活跃 warp 数均值) | 49.18049285136236 warp |
| `sm__warps_active.max.per_cycle_active`(每活跃周期 SM 活跃 warp 数最大值) | 51.40732174004603 warp |
| `sm__warps_active.min.per_cycle_active`(每活跃周期 SM 活跃 warp 数最小值) | 47.71944118157283 warp |
| `smsp__warps_active.avg.per_cycle_active`(每活跃周期 SM 子分区活跃 warp 数均值) | 11.78908454930471 warp |
| `smsp__warps_eligible.avg.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数均值) | 0.518959565445149 warp |
| `smsp__warps_eligible.max.per_cycle_active`(每活跃周期 SM 子分区可发射 warp 数最大值) | 0.6526855415611488 warp |
| `sm__inst_executed.avg.per_cycle_active`(每活跃周期 SM 平均执行指令数) | 1.2632166438385524 inst/cycle |
| `smsp__issue_active.avg.per_cycle_active`(SM 子分区发射周期占活跃周期的平均比值) | 0.30740983487237594 cycle/cycle |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`(SM 子分区发射活跃度占持续峰值, active) | 30.740983487237592 % |
| `smsp__inst_executed.avg`(每个 SM 子分区平均执行的 warp 指令数) | 14073.435897435897 inst |
| `smsp__inst_executed.sum`(动态 warp 指令总数) | 4390912.0 inst |
| `smsp__thread_inst_executed_per_inst_executed.ratio`(每条 warp 指令平均执行线程数) | 32.0 thread/warp |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`(FMA 管线指令吞吐占持续峰值, active) | 8.955640385422573 % |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed`(FMA 管线指令吞吐占持续峰值, elapsed) | 8.156027625525313 % |
| `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`(ALU 管线指令吞吐占持续峰值, active) | 32.99446457787264 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active`(访存管线指令吞吐占持续峰值, active) | 9.426989879392181 % |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed`(访存管线指令吞吐占持续峰值, elapsed) | 8.585292237395068 % |
| `sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active`(特殊函数管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active`(地址运算管线指令吞吐占持续峰值, active) | 22.8099898244436 % |
| `sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active`(双精度管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active`(统一数据管线指令吞吐占持续峰值, active) | 0.0 % |
| `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active`(ALU 管线活跃周期占持续峰值, active) | 32.99446457787264 % |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`(FMA 管线活跃周期占持续峰值, active) | 10.3696888673314 % |
| `sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active`(TMA 管线活跃周期占持续峰值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`(张量管线活跃周期占持续峰值均值, active) | 0.0 % |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值均值, elapsed) | 0.0 % |
| `sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed`(张量管线活跃周期占持续峰值最大值, elapsed) | 0.0 % |
| `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg`(每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量) | 0.0 op/SM |
| `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`(稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`(张量内存活跃周期占持续峰值, elapsed) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `smsp__sass_inst_executed_op_utcmma.sum`(UTCMMA 指令总数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`(显存吞吐占持续峰值, elapsed) | 64.42450182872999 % |
| `dram__bytes_read.sum`(显存读取总量) | 41949184.0 byte |
| `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`(显存读取吞吐占持续峰值, elapsed) | 32.29127254382646 % |
| `dram__bytes_read.sum.per_second`(显存读取带宽) | 1585141475211.6082 byte/s |
| `dram__bytes_write.sum`(显存写入总量) | 41743872.0 byte |
| `dram__bytes_write.sum.pct_of_peak_sustained_elapsed`(显存写入吞吐占持续峰值, elapsed) | 32.13322928490352 % |
| `dram__sectors_read.sum`(显存读取扇区总数) | 1310912.0 sector |
| `dram__sectors_write.sum`(显存写入扇区总数) | 1304496.0 sector |
| `sm__icc_requests.sum`(一级指令缓存未命中后的 ICC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `gcc__cache_requests_type_instruction.sum`(下一级指令缓存未命中后的 GCC 取指请求数) | N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项) |
| `l1tex__t_sector_hit_rate.pct`(L1/TEX 扇区命中率, 按有效查找计) | 0.0 % |
| `lts__t_sector_hit_rate.pct`(L2 扇区命中率, 按有效查找计) | 62.2705552287084 % |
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
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 长记分牌等待) | 31.948101865237557 inst |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 短记分牌等待) | 0.8368963248468402 inst |
| `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 固定延迟依赖等待) | 1.1762045045270657 inst |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 线程块屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_membar_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 内存屏障等待) | 0.0 inst |
| `smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 计算管线限流) | 0.3986014702433938 inst |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, MIO 队列限流) | 0.5482402839404709 inst |
| `smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流) | 0.01742686916472964 inst |
| `smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 纹理队列限流) | 0.0 inst |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 就绪但未被选中) | 0.6956980924172506 inst |
| `smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 等待分支解析) | 0.11980184269898259 inst |
| `smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 指令分派阻塞) | 0.13026156126279748 inst |
| `smsp__average_warps_issue_stalled_drain_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 退出前等待访存完成) | 1.4595275551113611 inst |
| `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 无可用指令) | 0.2201572236122273 inst |
| `smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 休眠) | 0.0 inst |
| `smsp__average_warps_issue_stalled_misc_per_issue_active.ratio`(每条发射指令对应的停顿 warp 数, 其他等待) | 0.0 inst |
| `smsp__pcsamp_sample_count`(PC 采样总数) | 1701 sample |
| `smsp__pcsamp_warps_issue_stalled_long_scoreboard`(PC 样本数, 长记分牌等待) | 1424 warp |
| `smsp__pcsamp_warps_issue_stalled_short_scoreboard`(PC 样本数, 短记分牌等待) | 43 warp |
| `smsp__pcsamp_warps_issue_stalled_wait`(PC 样本数, 固定延迟依赖等待) | 55 warp |
| `smsp__pcsamp_warps_issue_stalled_barrier`(PC 样本数, 线程块屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`(PC 样本数, 计算管线限流) | 10 warp |
| `smsp__pcsamp_warps_issue_stalled_mio_throttle`(PC 样本数, MIO 队列限流) | 7 warp |
| `smsp__pcsamp_warps_issue_stalled_lg_throttle`(PC 样本数, 局部或全局访存队列限流) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_not_selected`(PC 样本数, 就绪但未被选中) | 19 warp |
| `smsp__pcsamp_warps_issue_stalled_dispatch_stall`(PC 样本数, 指令分派阻塞) | 3 warp |
| `smsp__pcsamp_warps_issue_stalled_drain`(PC 样本数, 退出前等待访存完成) | 66 warp |
| `smsp__pcsamp_warps_issue_stalled_no_instructions`(PC 样本数, 无可用指令) | 11 inst |
| `smsp__pcsamp_warps_issue_stalled_selected`(PC 样本数, 被选中发射) | 56 warp |
| `smsp__pcsamp_warps_issue_stalled_branch_resolving`(PC 样本数, 等待分支解析) | 5 branches |
| `smsp__pcsamp_warps_issue_stalled_membar`(PC 样本数, 内存屏障等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_sleeping`(PC 样本数, 休眠) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_misc`(PC 样本数, 其他等待) | 0 warp |
| `smsp__pcsamp_warps_issue_stalled_tex_throttle`(PC 样本数, 纹理队列限流) | 0 warp |

</details>
