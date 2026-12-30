# MXFP4 → FP8 · original · 上游融合实现

[全部报告](../README.md) · [源码](../../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L15) · 独立参照

## 建议的优化方向 · 用完整 GEMM 判断解码是否仍值得优化

**本版指标**　Tensor 活跃 93.95%，math_pipe_throttle 只有 0.10%。barrier 占 54.62%，热点集中在 WGMMA 等待点。等待样本可与 Tensor 工作重叠，不能按 54.62% 推算可节省时间。

**改哪里**　用[上游取尺度和查表](../../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L57)作终点参照。固定 TMA 和 RS 流水，只对比解码路径的替换。

**验证标准**　对照 QGMMA 数、TMA 请求、动态指令和两组速度。按当前管线活跃程度，继续压缩少数整数指令的整核收益估计不足 1%，低置信度。

**实验回看**　[prmt](prmt.md) 和 [dp4a](dp4a.md) 相对原版 mixed 耗时分别为 +0.055% 和 −0.227%。两版都逐位一致。当前数据不足以推荐替换上游。

## 本版改动与证据

**mixed 整核 2071.23 μs，265.43 TFLOP/s。**

上游直接用 DP4A、内联 PRMT 和 LOP3 完成指数选择、查表及符号合并。dequant_fused.cuh 第 20 行有 1752 个映射样本，主等待点为 0x2690 的 WARPGROUP.DEPBAR。上游只测完整 GEMM，独立实验从寄存器接口开始，未另造原版独立计时。

H20-3e，4096 × 8192 × 8192，E4M3 × E2M1，G32 E8M0，FP32 累加、FP16 输出。两组全量校验通过。unit 误差为 0，mixed 对 FP32 的相对 L2 为 0.00188028，最大绝对误差为 1.68178。本版提供逐位比对的参考输出。

## 相邻实测

完整 GEMM，CUDA Event 测量，中位数及 14 个组均值的最小值至最大值。原版为独立参照。

| 版本 | 直接父版 | unit μs | mixed μs | mixed TFLOP/s | 结论 |
|---|---|---|---|---|---|
| [prmt](prmt.md) | bits | 2066.95 (2066.21–2068.11) | 2072.37 (2066.08–2073.46) | 265.28 | 主线终点 |
| [dp4a](dp4a.md) | prmt | 2067.45 (2066.22–2068.77) | 2066.53 (2065.63–2067.49) | 266.03 | 对照 |
| [original](original.md) | — | 2067.24 (2066.36–2068.64) | 2071.23 (2064.60–2072.97) | 265.43 | 独立参照 |

## NCU 分解

mixed，整核单次采集。[指标与分母](../README.md#指标定义) · [实验设置和校验阈值](../README.md#验证口径)。PC 样本占比与整核节时比例不能等同。

| 分类 | 指标 | prmt | dp4a | **original** |
|---|---|---|---|---|
| 计算 | Tensor 活跃 % | 93.92 | 93.84 | 93.95 |
| 计算 | ALU 活跃 % | 19.63 | 16.42 | 14.30 |
| 计算 | 执行指令 M | 199.98 | 194.06 | 181.74 |
| 调度 | 寄存器/线程 | 168 | 168 | 168 |
| 调度 | 占用率 % | 18.75 | 18.75 | 18.75 |
| 调度 | 可发射 warp/SMSP | 0.19 | 0.19 | 0.18 |
| 调度 | 发射活跃 % | 18.02 | 17.49 | 16.38 |
| 异步 | TMA 读 | 288,768 | 288,768 | 288,768 |
| 异步 | TMA 写 | 3,008 | 3,008 | 3,008 |
| 全局 | 读请求 | 13,536 | 13,536 | 13,536 |
| 全局 | 读扇区 | 28,416 | 28,416 | 28,416 |
| 全局 | 写请求 | 0 | 0 | 0 |
| 全局 | 写扇区 | 0 | 0 | 0 |
| 缓存 | L2 命中 % | 66.60 | 66.30 | 66.18 |
| 显存 | DRAM 读 MiB | 588.76 | 599.18 | 588.97 |
| 显存 | DRAM 写 MiB | 62.95 | 63.43 | 62.67 |
| 共享 | 动态 KiB/CTA | 158 | 158 | 158 |
| 共享 | 读指令 M | 6.29 | 6.29 | 6.29 |
| 共享 | 读冲突 | 10,115 | 7,202 | 6,442 |
| 共享 | 写冲突 | 6,494 | 6,411 | 6,704 |
| PC | 样本数 | 135,430 | 135,498 | 135,414 |
| PC | no_instructions % | 0.34 | 0.37 | 0.35 |
| PC | math_pipe_throttle % | 0.15 | 0.11 | 0.10 |
| PC | barrier % | 53.02 | 53.91 | 54.62 |
| PC | long_scoreboard % | 31.37 | 31.49 | 31.58 |
| PC | short_scoreboard % | 1.83 | 1.82 | 1.83 |
| PC | wait % | 5.60 | 4.85 | 4.43 |

[gemm 采集](../../../codex-output/mxfp4/gemm_original.ncu-rep) · [PC 热点](../../../codex-output/mxfp4/kda/stall_hotspots_gemm_original.txt) · [SASS](../../../codex-output/mxfp4/original/gemm.sass)

<details>
<summary>复现与覆盖 · KDA 118/123</summary>

[统一复现方法](../README.md#复现) · [本版计时记录与构建参数](../../../codex-output/mxfp4/original/) · [覆盖清单](../../../codex-output/mxfp4/kda/coverage.json)

整核 grid/block 78/384，NCU 匹配第 6 次 humming。每份报告 2133 项原始数据，5 项未出现在本机指标清单。

</details>
