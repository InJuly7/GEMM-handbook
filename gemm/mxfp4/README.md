# Humming · MXFP4 → FP8 融合反量化

**只读主线就看 [scalar](kernels/scalar.cu#L22) → [bits](kernels/bits.cu#L22) → [prmt](kernels/prmt.cu#L14)。** 第四个文件 [dp4a](kernels/dp4a.cu#L11) 是对照。只需比较每个文件开头的 `decode`，后半段是相同的独立测试。

H20-3e，dense GEMM，M × N × K = 4096 × 8192 × 8192。混合尺度下，完整 GEMM 从 **5.389 ms 到 2.072 ms，提速 2.60×**。同批 Humming 原版为 2.071 ms，主线终点慢 0.055%，两者表现接近。

## 主线与对照

| 版本 · 报告 | 角色 | 直接父版 | unit μs / 倍速 | mixed μs / 倍速 | mixed TFLOP/s | 相对原版耗时 |
|---|---|---|---|---|---|---|
| [scalar](reports/scalar.md) | 主线起点 | — | 5363.83 / — | 5388.65 / — | 102.02 | +160.17% |
| [bits](reports/bits.md) | 主线 | scalar | 4062.65 / 1.320× | 4060.49 / 1.327× | 135.39 | +96.04% |
| [prmt](reports/prmt.md) | 主线终点 | bits | 2066.95 / 1.966× | 2072.37 / 1.959× | 265.28 | +0.06% |
| [dp4a](reports/dp4a.md) | 对照 | prmt | 2067.45 / 0.9998× | 2066.53 / 1.003× | 266.03 | -0.23% |
| [original](reports/original.md) | 独立参照 | — | 2067.24 / — | 2071.23 / — | 265.43 | +0.00% |

倍速取直接父版耗时除以本版耗时。相对原版一列只看 mixed，正数表示更慢。所有版本的两组 FP16 输出均与上游逐位相同。主线要求两种输入、正反两轮、两种计时范围都通过噪声检查。

| 本版信号 | 下一步及策略 ID | 验证结果 |
|---|---|---|
| [scalar](reports/scalar.md) 的浮点路径有 588 条静态 F2FP，Tensor 活跃 38.97% | [bits](kernels/bits.cu#L22) 直接拼 E4M3 字节，`quantized-representation` | F2FP 降至 44 条，mixed 整核节时 24.65% |
| [bits](reports/bits.md) 的 ALU 活跃 87.09%，执行 1240.74 M 条指令 | [prmt](kernels/prmt.cu#L14) 两张四字节表，每条 PRMT 选四个结果，`packed-fp4-software-decode` | 执行指令降至 199.98 M，mixed 整核节时 48.96% |
| [prmt](reports/prmt.md) 的 Tensor 活跃已达 93.92%，仍用移位提尺度 | [dp4a](kernels/dp4a.cu#L11) 用点积选出一个尺度字节，`packed-int-dot` | mixed 整核快 0.28%，unit 和独立解码未稳定过线 |
| [dp4a](reports/dp4a.md) 比 [original](reports/original.md) 多 68 条静态 LOP3 | 对比上游内联 PTX 与 CUDA 内建函数 | 原版指令更少，整核中位耗时未更低。两处写法有差异，不能单独归因 |

<details>
<summary>独立解码实验 · 只计算 B 片段转换</summary>

| 版本 · 报告 | 角色 | 直接父版 | unit μs / 倍速 | mixed μs / 倍速 |
|---|---|---|---|---|
| [scalar](reports/scalar.md) | 主线起点 | — | 77.02 / — | 77.14 / — |
| [bits](reports/bits.md) | 主线 | scalar | 66.15 / 1.164× | 66.07 / 1.167× |
| [prmt](reports/prmt.md) | 主线终点 | bits | 30.25 / 2.187× | 30.13 / 2.193× |
| [dp4a](reports/dp4a.md) | 对照 | prmt | 30.20 / 1.002× | 30.26 / 0.996× |

每线程 4 个权重字和 1 个尺度字，写 8 个 FP8 打包字。共 2,097,152 个片段，逻辑读 32 + 8 MiB，写 64 MiB。尺度按寄存器片段展开，与原始 G32 尺度张量的 2 MiB 不同。输出分成两段连续 uint4 以合并写入。完整 GEMM 在寄存器中消费结果，没有这次全局写回。两个范围的耗时不能直接相减或相加。

</details>

## 从上游追到寄存器

固定 [Humming 2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc)，上游代码沿用 [Apache 2.0](LICENSE)。拆解从寄存器中的 B 片段开始，所有整核实验都保留上游打包、TMA、WGMMA 和输出处理。

1. [实际调度](../../third-party/humming/humming/kernel/humming.py#L771) 在 M ∈ [4096, 4224) 选中 CTA 88×256×128、warp 88×32×128、4 stages、每 SM 1 CTA、warp specialization、TMA、WGMMA RS，关闭 Stream-K。A 为 E4M3，每 token 的输入尺度设为 1。B 为 E2M1，沿 K 每 32 个数共用 E8M0 尺度。累加配置为 FP32，输出 FP16。
2. [离线转换](../../third-party/humming/humming/transform.py#L343) 读取 B[N,K]，每字从低到高装 8 个 nibble。[归一化负零](../../third-party/humming/humming/include/humming/kernel/process_mxfp4.cuh#L55) 后按 [模式 2](../../third-party/humming/humming/transform.py#L737) 重排符号。设原始 E8M0 字节为 b，本实验跨度 ≤ 11，片段指数 e = b − min(b) + 1，落在 1 到 12。更宽跨度会触发上游重定标，未覆盖。
3. [transform_b](../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L85) 调用 [fused_dequant_for_mxfp4](../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L57)，模板参数为 Float8E4M3、2、true。每字含 8 个三位幅值，低四个数的符号在位 3、11、19、27，高四个在位 7、15、23、31。每个尺度字含 4 个指数。解码后每 4 个寄存器交换中间两个，适配 RS。
4. [幅值表](../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L15) 的内部 FP8 值为 E2M1 × 2^(e−6)，非零幅值范围 2^−6 到 384。[张量尺度](../../third-party/humming/humming/transform.py#L391) 为 2^(min(b)−128)，[指数补偿](../../third-party/humming/humming/include/humming/arith/exp_offset.cuh#L21) 在 [输出阶段](../../third-party/humming/humming/include/humming/arith/epilogue_arith.cuh#L72) 乘 2^6，合并得到 E2M1 × 2^(b−127)。

## 验证口径

- **输入**　种子 1729。unit 用 ±1 和 b=127。mixed 的 A 从 [−1,1) 量化为 E4M3，B 均匀抽 16 种编码，b 均匀抽 116 到 127。独立版用 xorshift32 生成同分布片段，整核用 PyTorch 生成逻辑矩阵。
- **正确性**　独立版用主机浮点表和 CUDA FP8 转换校验全部 67,108,864 字节。整核用未重排的权重和 FP32 矩阵乘法作参考，关闭 TF32。unit 误差为 0。mixed 原版相对 L2 为 0.00188028、最大绝对误差 1.68178，超过初测阈值 0.001 和 1。正式测试固定上限为 0.003 和 2，并要求拆解版的 33,554,432 个 FP16 结果逐位等于原版。两项均在计时前后检查。
- **时间**　CUDA Event 只包围目标 launch，排除输入准备、权重转换、JIT、参考计算和 NCU。5 次预热含首次校验，7 组各 3 次取组均值。表中为正反序共 14 个组均值的中位数，范围见各页。TFLOP/s = 2MNK / (μs × 10⁶)。各轮新进程，额外正反两轮 A/A，取父子各自中位数相对变化绝对值的较大者。正常计时使用设备自动频率，未锁频。小于噪声或反向的结果保留为对照。
- **范围**　[整核驱动](tools/gemm.py) 复用调度结果和 launcher，只为定制版在生成的 JIT 源码前嵌入同一份 `decode`。按版本隔离运行时缓存并检查不同 kernel ID。五份 cubin 摘要各异，静态 SASS 均有 32 条 QGMMA.64x88x32.F32.E4M3.E4M3。原版独立参照保留原始函数。


## 复现

在项目根目录运行。若已有实验记录，先备份并移走原目录，使用新的 `codex-output/mxfp4/` 输出目录。只跑一个独立文件可直接执行前两行。

```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/mxfp4/kernels/prmt.cu -o /tmp/mx-prmt
/tmp/mx-prmt mixed
git submodule update --init third-party/humming
bash gemm/mxfp4/tools/run.sh
python3 gemm/mxfp4/tools/check.py
```

完整流程需要 Humming 的 Python 依赖、CUDA bindings 和可采集 NCU 的 H20。实测 H20-3e 78 SM，驱动 580.105.08，PyTorch 2.8.0+cu128，CUDA 12.8.93，NCU 2025.1.1。[运行脚本](tools/run.sh) 固定 nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a，整核 NVRTC compute_90a + ptxas sm_90a -O3 --register-usage-level=10，均含行号，关闭 NVRTC PCH。[检查脚本](tools/check.py) 逐边调用 check_step.py，策略库版本 7278463。跳过采集可设 PROFILE=0。

<details>
<summary>NCU 与 KDA 复现 · 9 份报告</summary>

mixed 单独启动。整核 humming 的 grid/block 为 78/384，独立 transform_b 为 8192/256。按函数名精确匹配，跳过 5 次采第 6 次。full 加 FMA 指标，导入源码，kernel replay，cache-control all，clock-control base，39 passes。只用独立 CUDA Event 耗时。下列命令用 [KDA](../../third-party/kda) 9d6c4c1 离线分析，实测本机 NCU 2026.4.0。

```bash
d=codex-output/mxfp4
args=()
for p in "$d"/{gemm,micro}_*.ncu-rep; do
  tag=${p##*/}
  args+=(--report "$p" --tag "${tag%.ncu-rep}")
done
python3 -B .agents/skills/kernel-report/scripts/analyze.py "${args[@]}" --hotspots --out "$d/kda"
```

每份提取 2133 个原始指标，KDA 有效 118/123。[缺失的 5 项](../fp16/legacy/docs/reports.md#L178) 与同设备查询清单核对均不可用，另有 6 个 CTC 项不可访问。[本地原始记录](../../codex-output/mxfp4/) 含 env.txt、四轮 JSON、构建日志、JIT 源码与命令、cubin、SASS 和 NCU 报告。[KDA 输出](../../codex-output/mxfp4/kda/) 含 coverage.json、metrics_all、metrics_key、rules 与 stall_hotspots。原始文件由 Git 忽略。

</details>

## 指标定义

管线活跃分母为 elapsed，调度分母为 active。Tensor 使用含 QGMMA 的组合管线计数，不能直接等同于理论算力利用率。普通全局请求不含 TMA。扇区为 32 B。PC 各项用对应样本数除以 `smsp__pcsamp_sample_count`，热点文件按可映射 PC 聚合，两个分母会略有差异。静态指令数来自 cuobjdump，动态指令来自 NCU。

| 分类 | 名称 | 原始指标 | 换算 |
|---|---|---|---|
| 计算 | Tensor 活跃 % | `sm__pipe_tensor_type_hmma_hgmma_qgmma_imma_igmma_bmma_bgmma_cycles_active.avg.pct_of_peak_sustained_elapsed` | 原值 |
| 计算 | ALU 活跃 % | `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed` | 原值 |
| 计算 | 执行指令 M | `smsp__inst_executed.sum` | ÷10⁶ |
| 调度 | 寄存器/线程 | `launch__registers_per_thread` | 原值 |
| 调度 | 占用率 % | `sm__warps_active.avg.pct_of_peak_sustained_active` | 原值 |
| 调度 | 可发射 warp/SMSP | `smsp__warps_eligible.avg.per_cycle_active` | 原值 |
| 调度 | 发射活跃 % | `smsp__issue_active.avg.pct_of_peak_sustained_active` | 原值 |
| 异步 | TMA 读 | `smsp__sass_inst_executed_op_tma_ld.sum` | 原值 |
| 异步 | TMA 写 | `smsp__sass_inst_executed_op_tma_st.sum` | 原值 |
| 全局 | 读请求 | `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | 原值 |
| 全局 | 读扇区 | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | 原值 |
| 全局 | 写请求 | `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` | 原值 |
| 全局 | 写扇区 | `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` | 原值 |
| 缓存 | L2 命中 % | `lts__t_sector_hit_rate.pct` | 原值 |
| 显存 | DRAM 读 MiB | `dram__bytes_read.sum` | ÷2²⁰ |
| 显存 | DRAM 写 MiB | `dram__bytes_write.sum` | ÷2²⁰ |
| 共享 | 动态 KiB/CTA | `launch__shared_mem_per_block_dynamic` | ÷1024 |
| 共享 | 读指令 M | `smsp__sass_inst_executed_op_shared_ld.sum` | ÷10⁶ |
| 共享 | 读冲突 | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | 原值 |
| 共享 | 写冲突 | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` | 原值 |
| PC | 样本数 | `smsp__pcsamp_sample_count` | 原值 |
| PC | no_instructions % | `smsp__pcsamp_warps_issue_stalled_no_instructions` | 除以总样本 × 100 |
| PC | math_pipe_throttle % | `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle` | 除以总样本 × 100 |
| PC | barrier % | `smsp__pcsamp_warps_issue_stalled_barrier` | 除以总样本 × 100 |
| PC | long_scoreboard % | `smsp__pcsamp_warps_issue_stalled_long_scoreboard` | 除以总样本 × 100 |
| PC | short_scoreboard % | `smsp__pcsamp_warps_issue_stalled_short_scoreboard` | 除以总样本 × 100 |
| PC | wait % | `smsp__pcsamp_warps_issue_stalled_wait` | 除以总样本 × 100 |
