# FP16 HGEMM · 18 份主线测试报告

> 历史实验。部分版本合并了多项变化。请从 [FP16 单项实验与测试报告](../../../README.md) 查看直接父版、未提速版本及原版覆盖。

**从本版指标选择下一项实验。** 点击第一列看指标缺口、源码位置和验证标准。每行的结果是验证版本相对本版的变化。M 表示百万，PC 占比不能直接换算成节时。

这些建议根据已有采样回看设计选择，未测方案单独标明。直接父版用于判断单项收益，阅读顺序还包括失败实验、重设基线和原版参照。实测设备为 H20-3e，M×N×K 为 4096×8192×8192。

| 本版报告 | 本版 NCU 信号 | 建议的优化方向 | 验证版本 | 随机输入结果 |
| --- | --- | --- | --- | --- |
| SM80 [simt_half2](shared/reports/simt_half2.md) | 写 15.97 扇区/请求 | 先合并 B 读和 C 写 | [simt_coalesced](shared/reports/simt_coalesced.md) | 写扇区减半，未稳定加速 |
| SM80 [simt_coalesced](shared/reports/simt_coalesced.md) | 读请求 1610.613 M | 沿 K 分块，让 CTA 共用 A、B | [smem_tiling](shared/reports/smem_tiling.md) | 节时 63.16% |
| SM80 [smem_tiling](shared/reports/smem_tiling.md) | 全局读和共享写各 134.218 M | 把协作拷贝从 2 B 扩到 16 B | [vectorized_copy](shared/reports/vectorized_copy.md) | 节时 12.11% |
| SM80 [vectorized_copy](shared/reports/vectorized_copy.md) | 共享读 1610.61 M，HMMA 为 0 | 让 warp 用 MMA 复用矩阵片段 | [mma](shared/reports/mma.md) | 节时 54.50% |
| SM80 [mma](shared/reports/mma.md) | 共享读 268.44 M，MIO 限流 37.87% | 用 ldmatrix 消除手动拼片段 | [ldmatrix](shared/reports/ldmatrix.md) | 节时 0.99%，波前几乎不变 |
| SM80 [ldmatrix](shared/reports/ldmatrix.md) | 共享读波前约为理想值的 4 倍 | 先给 B 的共享内存行尾补 8 个 half | [smem_padding](shared/reports/smem_padding.md) | 节时 19.58% |
| SM80 [smem_padding](shared/reports/smem_padding.md) | 读波前仍多约 134 M | 只改 A 的共享布局，用 XOR 分散半行 | [smem_swizzle](shared/reports/smem_swizzle.md) | 节时 2.79% |
| SM80 [smem_swizzle](shared/reports/smem_swizzle.md) | 普通全局读、共享写各 16.777 M | 用单级 cp.async 去掉寄存器中转 | [cp_async](shared/reports/cp_async.md) | 节时 8.72% |
| SM80 [cp_async](shared/reports/cp_async.md) | 长依赖 17.51%，提交后立即等 | 固定 .ca，先测共享双缓冲 | [double_buffer_ca](../../src/legacy/shared/experiments/double_buffer_ca.hpp#L70) | 长依赖下降，耗时增加 2.65% |
| SM80 [smem_double_buffer](shared/reports/smem_double_buffer.md) | 屏障 19.18%，长依赖仅 0.98% | 三级流水保留一组在途拷贝 | [multistage_pipeline](shared/reports/multistage_pipeline.md) | 节时 2.55% |
| SM80 [multistage_pipeline](shared/reports/multistage_pipeline.md) | 短依赖 8.21%，长依赖 0.90% | 先固定单套片段，再测预载 | [single_register_buffer](shared/reports/single_register_buffer.md) | 重设基线，下一步测双缓冲 |
| SM80 [single_register_buffer](shared/reports/single_register_buffer.md) | 短依赖 10.49%，屏障 15.45% | 双套 RA、RB 交替，提前一片加载 | [register_double_buffer](shared/reports/register_double_buffer.md) | 节时 6.69% |
| SM80 [register_double_buffer](shared/reports/register_double_buffer.md) | 短依赖 0.96%，HMMA 92.32% | 先试蛇形遍历，再拆分访存对照 | [warp_swizzle](../../src/legacy/shared/experiments/warp_swizzle.hpp#L202) | 蛇形遍历未越过噪声 |
| SM80 [leetcuda_hgemm](shared/reports/leetcuda_hgemm.md) | HMMA 92.59%，长依赖 0.14% | 为 WGMMA 对齐布局和调度 | SM90 [mma](standalone/mma.md) | 跨章对齐，不算单项收益 |
| SM90 [mma](standalone/mma.md) | HMMA 92.47%，每线程 128 个寄存器 | 用 WGMMA 从共享内存直接读取 A、B | [wgmma](standalone/wgmma.md) | 节时 32.60% |
| SM90 [wgmma](standalone/wgmma.md) | SM 活跃极差 7.29%，尾轮仅 20 块 | 只切最后 20 个 tile 的 K，补齐尾波 | [stream_k](standalone/stream_k.md) | 节时 5.81% |
| SM90 [stream_k](standalone/stream_k.md) | L2 命中 71.30%，DRAM 读 1.877 GB | 每 8 个 M 块复用 B | [group_m](standalone/group_m.md) | 节时 0.26% |
| SM90 [group_m](standalone/group_m.md) | 屏障 87.55%，HGMMA 98.54% | 尝试后移第二组 WGMMA 等待 | [split_wait](../../src/legacy/standalone/split_wait.cu#L127) | 未稳定加速，保留 group_m |

<details>
<summary>各版计时、直接父版和 NCU 指标数</summary>

| 主线报告 | 直接父版 | 随机 ms | 指标数 |
| --- | --- | ---: | ---: |
| SM80 [simt_half2](shared/reports/simt_half2.md) | — | 61.12418 | 17 |
| SM80 [simt_coalesced](shared/reports/simt_coalesced.md) | simt_half2 | 61.05955 | 24 |
| SM80 [smem_tiling](shared/reports/smem_tiling.md) | simt_coalesced | 22.49461 | 24 |
| SM80 [vectorized_copy](shared/reports/vectorized_copy.md) | smem_tiling | 19.77064 | 25 |
| SM80 [mma](shared/reports/mma.md) | vectorized_copy | 8.99615 | 23 |
| SM80 [ldmatrix](shared/reports/ldmatrix.md) | mma | 8.90696 | 22 |
| SM80 [smem_padding](shared/reports/smem_padding.md) | ldmatrix | 7.16255 | 22 |
| SM80 [smem_swizzle](shared/reports/smem_swizzle.md) | smem_padding | 6.96271 | 26 |
| SM80 [cp_async](shared/reports/cp_async.md) | smem_swizzle | 6.35543 | 24 |
| SM80 [smem_double_buffer](shared/reports/smem_double_buffer.md) | l2_prefetch | 6.68377 | 23 |
| SM80 [multistage_pipeline](shared/reports/multistage_pipeline.md) | smem_double_buffer | 6.51313 | 23 |
| SM80 [single_register_buffer](shared/reports/single_register_buffer.md) | — | 6.65686 | 23 |
| SM80 [register_double_buffer](shared/reports/register_double_buffer.md) | single_register_buffer | 6.21168 | 27 |
| SM80 [leetcuda_hgemm](shared/reports/leetcuda_hgemm.md) | — | 6.19349 | 28 |
| SM90 [mma](standalone/mma.md) | — | 6.19525 | 29 |
| SM90 [wgmma](standalone/wgmma.md) | mma | 4.17550 | 31 |
| SM90 [stream_k](standalone/stream_k.md) | wgmma | 3.93270 | 31 |
| SM90 [group_m](standalone/group_m.md) | stream_k | 3.92246 | 31 |

</details>

**对照归属**　[SM80 的 12 个实验](shared/results.md)分为异步搬运和流水级数 5 个、双寄存器之后的遍历与写回 7 个。[SM90 的 3 个实验](standalone/README.md)按 split_wait → permute_b → warpgroup_store 依次叠加，见末页。框架配置单列，B 重排的端到端实验见[形状分析](dispatch/shape.md)。

<a id="metrics"></a>

## 指标怎么读

- 计算看 HMMA 或 HGMMA 各自的稠密 FP16 持续峰值，分母为 elapsed 周期。两者峰值不同。FMA 管线活跃度包含其他算术，不能单独当作 half2 吞吐。
- 资源看每线程寄存器、每块静态加动态共享内存（不含驱动保留量）。占用、可发射 warp 与发射活跃用 active 周期。SM 活跃极差为 100 × (1 − 最小活跃周期 / 最大活跃周期)，用于判断负载偏斜。
- 全局扇区为 32 B，扇区/请求按对应计数相除，无请求记为 —。必须同时看指令宽度、有效 lane 和扇区总数。L1TEX 全局读可含异步拷贝，普通读与 LDGSTS 按指令另列。LDGSTS 扇区/请求按两条缓存路径的扇区之和除以专属请求数，计数口径与 L1TEX 总读不同。
- 普通共享读与 LDSM、GMMA 分开。读波前包含完成访问所需的工作，不能全算作冲突。M 是百万，GB 为十亿字节，KiB 为 1024 字节。跨 replay 的独立计数可能有小幅偏差。
- PC 类别按全部样本计算，含 selected，排除重复的 not_issued 子项。热点行和单条指令按 KDA 可定位样本计算，二者可重叠。barrier 也可能包含 WARPGROUP.DEPBAR。样本比例和距峰值的百分点均不直接预测节时。

### 预期值怎么估算

- **共享读波前**　按每波前 128 B 估算。每轮 A 有 4 条 x4，B 有 4 条 x2，每个 8×8 FP16 矩阵占 128 B。两类指令各半时，无冲突参考值为 LDSM 总量 × (4+2)/2。这个估算只适用于这里的片段组合。
- **输出写扇区**　4096×8192 个 FP16 元素共 67,108,864 B。每个 32 B 扇区都写满、只写一次时，下限是 2.097 M。受线程映射限制时还要另外计算每条 warp 指令能写满多少个扇区。
- **计算路径**　同一 H20 的 NCU 原始计数中，稠密 FP16 HMMA 和 HGMMA 的每 SM 每周期持续峰值分别为 682.67 和 1024 次浮点运算。将下表对应吞吐指标末尾的 `pct_of_peak_sustained_elapsed` 换成 `peak_sustained` 可查。只有两版频率、工作量和峰值利用率相近时，峰值比才适合估算节时。

<details>
<summary>如何从 PC 采样定位到代码</summary>

| 样本类别 | 优先检查的位置 | 用什么交叉验证 |
| --- | --- | --- |
| lg_throttle | 全局或局部访存指令队列 | 全局读写请求、每请求扇区、局部内存溢出 |
| long_scoreboard | 依赖 L1TEX 返回结果的位置 | 加载指令、缓存、预取距离和等待位置 |
| short_scoreboard | 依赖 MIO 结果的位置，例如共享读后立即使用 | 共享读波前、bank 冲突、片段预载 |
| mio_throttle | MIO 指令队列，例如密集共享访存 | LDSM、读写指令和波前 |
| math_pipe_throttle | 计算管线繁忙时等待发射的指令 | 对应管线吞吐、可发射 warp、整核计时 |
| barrier / warpgroup_arrive | CTA 同步、异步组完成或 warpgroup 会合 | 按 PC 区分 BAR.SYNC 与 WARPGROUP.DEPBAR，再检查尾波 |

</details>

<details>
<summary>展开 NCU 原名与派生公式</summary>

| 类别 | 表中名称 | 原始计数或公式 |
| --- | --- | --- |
| 计算 | FMA 管线活跃 % | `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed` |
| 计算 | HMMA % | `sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed` |
| 计算 | HGMMA % | `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed` |
| 计算 | 总指令 M | `smsp__inst_executed.sum` |
| 资源与调度 | 寄存器/线程 | `launch__registers_per_thread` |
| 资源与调度 | 共享 KiB/CTA | `launch__shared_mem_per_block_static + launch__shared_mem_per_block_dynamic` |
| 资源与调度 | 实测占用 % | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| 资源与调度 | 可发射 warp/SMSP | `smsp__warps_eligible.avg.per_cycle_active` |
| 资源与调度 | 发射活跃 % | `smsp__issue_active.avg.pct_of_peak_sustained_active` |
| 资源与调度 | SM 活跃极差 % | `100 × (1 − sm__cycles_active.min / sm__cycles_active.max)` |
| 全局访存 | 普通全局读指令 M | `smsp__sass_inst_executed_op_global_ld.sum` |
| 全局访存 | 全局读请求 M | `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` |
| 全局访存 | 全局读扇区 M | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` |
| 全局访存 | 全局读扇区/请求 | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` |
| 全局访存 | 全局写请求 M | `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` |
| 全局访存 | 全局写扇区 M | `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` |
| 全局访存 | 全局写扇区/请求 | `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum / l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` |
| 全局访存 | 全局原子请求 M | `l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum` |
| 全局访存 | 全局原子扇区 M | `l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum` |
| 异步搬运 | LDGSTS 经 L1 M | `sm__sass_inst_executed_op_ldgsts_cache_access.sum` |
| 异步搬运 | LDGSTS 绕 L1 M | `sm__sass_inst_executed_op_ldgsts_cache_bypass.sum` |
| 异步搬运 | LDGSTS 扇区/请求 | `(sm__sass_l1tex_t_sectors_pipe_lsu_mem_global_op_ldgsts_cache_access.sum + sm__sass_l1tex_t_sectors_pipe_lsu_mem_global_op_ldgsts_cache_bypass.sum) / sm__sass_l1tex_t_requests_pipe_lsu_mem_global_op_ldgsts.sum` |
| 缓存与显存 | L1 命中 % | `l1tex__t_sector_hit_rate.pct` |
| 缓存与显存 | L2 命中 % | `lts__t_sector_hit_rate.pct` |
| 缓存与显存 | DRAM 读 GB | `dram__bytes_read.sum` |
| 缓存与显存 | DRAM 写 GB | `dram__bytes_write.sum` |
| 共享内存 | 共享读指令 M | `smsp__sass_inst_executed_op_shared_ld.sum` |
| 共享内存 | 共享写指令 M | `smsp__sass_inst_executed_op_shared_st.sum` |
| 共享内存 | LDSM 指令 M | `smsp__inst_executed_op_ldsm.sum` |
| 共享内存 | 共享 GMMA 指令 M | `smsp__sass_inst_executed_op_shared_gmma.sum` |
| 共享内存 | 共享读波前 M | `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` |
| 共享内存 | 共享读冲突 M | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` |
| 共享内存 | 共享写冲突 M | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` |
| PC 采样 | lg_throttle % | `100 × smsp__pcsamp_warps_issue_stalled_lg_throttle / smsp__pcsamp_sample_count` |
| PC 采样 | long_scoreboard % | `100 × smsp__pcsamp_warps_issue_stalled_long_scoreboard / smsp__pcsamp_sample_count` |
| PC 采样 | short_scoreboard % | `100 × smsp__pcsamp_warps_issue_stalled_short_scoreboard / smsp__pcsamp_sample_count` |
| PC 采样 | mio_throttle % | `100 × smsp__pcsamp_warps_issue_stalled_mio_throttle / smsp__pcsamp_sample_count` |
| PC 采样 | math_pipe_throttle % | `100 × smsp__pcsamp_warps_issue_stalled_math_pipe_throttle / smsp__pcsamp_sample_count` |
| PC 采样 | barrier % | `100 × smsp__pcsamp_warps_issue_stalled_barrier / smsp__pcsamp_sample_count` |
| PC 采样 | warpgroup_arrive % | `100 × smsp__pcsamp_warps_issue_stalled_warpgroup_arrive / smsp__pcsamp_sample_count` |

</details>

<a id="reproduce"></a>

## 实验口径与复现

**正确性与计时**　A[M,K]、原始 B[K,N] 和 C[M,N] 行主序。SM90 独立版在计时前预排 B。种子 `0x12345678` 和 `0x9abcdef0`，小整数取 ±1、±2，随机输入均匀分布于 [-0.5, 0.5)。逐个核对 33,554,432 个输出，参考为 cuBLAS FP32 累加。两组输入均通过才报告性能。

CUDA Event 正常计时不锁频，预热 5 次，7 批各 3 次。SM80 取三轮 21 个批均值的中位数，SM90 先取各进程中位数，再取四进程的中位数。稳定加速要求正逆两轮在两组输入上均超过同版波动。相邻倍速为父版耗时除以当前耗时，TFLOP/s 用 2MNK 除以秒数和 10¹²。优化建议中的实测降幅只适用于已测的父子组合，未测方向给出判据，不累加收益。

**采样**　项目源码 `49779c8`，H20-3e 78 SM，驱动 580.105.08，CUDA 12.8.93，`-O3 -std=c++17 -lineinfo`。SM80 章编译 sm_80、sm_90，在 sm_90 上实测。SM90 章使用 sm_90a。NCU 2025.1.1，单个随机输入 launch，full 加 FMA 指标，39 passes，kernel replay、cache all、clock base。离线读取使用 2026.4.0 和 KDA `9d6c4c1`。回放时间不参与加速比。

[SM80](shared/README.md) 用 `--profile` 和 `-k 'regex:^hgemm_' -s 5 -c 1`。复用拆分前 26 份 full 采样，按 SM90 指令编码哈希逐一核对，计时来自拆分后。SM90 补采 7 份独立实现和 1 份同轮 register_reuse，源码与 SASS 和计时存档一致。独立版跳过整数段 27 次和随机检查、预热 6 次。跨章重测沿用 SM80 过滤参数。

**不同采样的差异**　[SM90 演进表](standalone/README.md)原有 3 passes 数据保留。以 stream_k → group_m 为例，原 L2 命中率为 70.90% → 81.75%，本次 full 为 71.30% → 84.18%。两次 DRAM 读取均约 1.877 → 0.830 GB。以同批变化和独立计时为准，单次计数不足以估计波动。

<details>
<summary>复现命令和本地证据路径</summary>

从仓库根目录在空闲 H20 上运行，需要 NCU 性能计数权限、KDA 和 Nsight Compute 的 Python 接口。SM80 全套见[复测说明](shared/README.md)。SM90 单版示例如下，使用新的输出目录。

```bash
d=$(mktemp -d)
nvcc -O3 -std=c++17 -lineinfo -arch=sm_90a gemm/fp16/experiments/src/legacy/standalone/group_m.cu -lcublas -o "$d/group_m"
"$d/group_m"
ncu --set full --import-source yes --cache-control all --clock-control base \
    --replay-mode kernel --kernel-name-base function -k 'regex:^gemm$' -s 33 -c 1 \
    --metrics sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed \
    -o "$d/group_m" "$d/group_m"
python3 -B .agents/skills/kernel-report/scripts/analyze.py \
    --report "$d/group_m.ncu-rep" --tag group_m --out "$d/kda" --hotspots
```

单版命令仅供检查，完整正逆序计时见[独立版复测](standalone/README.md)。下列文件相对于本地 `codex-output/`，原始二进制与日志不随 Git 分发。

| 范围 | 计时 | NCU 与 KDA |
| --- | --- | --- |
| SM80 | `sm80-stages/verification.json` | `sm80/evidence/ncu/`、`sm80/kernel-names.json`、`sm80-stages/kda/` |
| SM90 | `humming-cuda/final/summary.json`、同目录四轮日志 | `humming-cuda/ncu-full/`、其中的 `kda/`、`sources.sha256`、`binaries.sha256` |
| 框架 | `humming-steps/summary.json`、`h20-shape/summary.json` | 两目录的 `kda/` 及 `h20-shape/cross/kda/` |

每个 KDA 目录含 `coverage.json`、`metrics_all_<标签>.json` 和热点输出（采集热点时）。主线与对照的逐项数值已写入各页。

</details>

<details>
<summary>34 份报告的覆盖与缺项</summary>

SM80 的 mma 提取 2134 个原始项，其他各份提取 2133 个，KDA 有效 118/123。下列 5 项未出现在本机 H20 指标查询清单中，按不可用处理。NCU 还提示 6 个 CTC 传输项不可访问，本文不使用这些项。

- `sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed`
- `sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`
- `smsp__sass_inst_executed_op_utcmma.sum`
- `sm__icc_requests.sum`
- `gcc__cache_requests_type_instruction.sum`

</details>
