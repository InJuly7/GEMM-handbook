# SM80 · multistage_pipeline · 三级共享内存流水

[全部报告](../../reports.md) · [源码](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp) · [本章实测](../results.md) · [上一版 smem_double_buffer](smem_double_buffer.md) · [下一版 single_register_buffer](single_register_buffer.md)

## 建议的优化方向 · 转向片段预载，先建立单套寄存器基线

**本版指标**　long_scoreboard 已降到 0.90%，short_scoreboard 仍占 8.21%。35,551 个短依赖样本集中在 HMMA 所在行。[片段数组](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp#L42)填完就被 [HMMA](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp#L58) 消费，继续增加共享级数无法直接拉开这段距离。

**改哪里**　先把两段 K=16 显式拆开，在 [single_register_buffer](single_register_buffer.md) 固定三级共享与一套 RA、RB。再只改片段预载和轮换，对比 [register_double_buffer](register_double_buffer.md)。这样可以排除更换主循环的影响。

**验证标准**　配对后期望短依赖和屏障下降、HMMA 上升。核对 LDSM 数量不变，监控寄存器压力。潜力中等，单套版只承担实验基线的作用。

**实验回看**　单套版 6.65686 ms，短依赖 10.49%。换双套后短依赖降至 0.96%，耗时降到 6.21168 ms，配对节时 6.69%。不能把 6.51313 ms 到 6.21168 ms 的全部差值归给预载。

**待验证**　缓存分支也值得保留。[带提示的 .cg](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp#L31) 下每个 LDGSTS 请求计 20 个扇区，[multistage_ca](../../../../src/legacy/shared/experiments/multistage_ca.hpp#L31) 为 16，耗时 6.38913 ms。两项开关一起变动，若要归因，需补同循环、无提示的 .cg 对照。预计收益小，置信度低。

## 本版改动与证据

**三级比双级快 2.55%，仍落后于单级。值得继续查片段加载与计算之间的依赖。**

随机输入 **6.51313 ms · 84.41 TFLOP/s**，范围 6.50720–6.51638 ms。相对 smem_double_buffer 为 **1.0262×**，耗时下降 2.55%，通过双输入判定。

H20-3e · M×N×K = 4096×8192×8192 · FP16 输入、累加和输出 · A、B、C 行主序。全量对照 cuBLAS FP32，小整数完全一致，均匀随机最大相对 L2 为 0.3318%（限 2%）。

[序言](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp#L66)先提交两块，用 wait_group 1 保证最早一块可读。稳态的写槽和读槽在三个位置轮转，[排空](../../../../src/legacy/shared/pipeline/multistage_pipeline.hpp#L76)用 wait_group 0 后算最后两块。

共享内存 33 → 49.5 KiB，实测占用保持约 36%。总指令减少 46.27 M，短依赖从 10.38% 降到 8.21%。同样的级数变化在 .ca 分支也生效，6.5239 → 6.3891 ms。

热点行 `v12.cu:96` 占可定位样本的 70.0%，其中 `math_pipe_throttle` 有 239,896 个样本。

## 相邻实测

| 位置 | 版本 | 整数 ms | 随机 ms | 随机 TFLOP/s |
| --- | --- | ---: | ---: | ---: |
| 上一版 | smem_double_buffer | 6.68138 | 6.68377 | 82.25 |
| 本版 | multistage_pipeline | 6.51153 | 6.51313 | 84.41 |
| 下一版 | single_register_buffer | 6.65677 | 6.65686 | 82.58 |

## NCU 分解

[指标原名、单位与分母](../../reports.md#metrics) · M 为百万，PC 采样占比不能直接换算成整核收益。

| 类别 | 指标 | 上一版 | 本版 | 下一版 |
| --- | --- | ---: | ---: | ---: |
| 计算 | HMMA % | 85.82 | **88.05** | 86.14 |
|  | 总指令 M | 476.23 | **429.97** | 402.03 |
| 资源与调度 | 寄存器/线程 | 76 | **76** | 76 |
|  | 共享 KiB/CTA | 33 | **49.5** | 49.5 |
|  | 实测占用 % | 36.43 | **36.25** | 36.37 |
|  | 可发射 warp/SMSP | 0.317 | **0.355** | 0.275 |
|  | 发射活跃 % | 13.07 | **12.10** | 11.07 |
| 全局访存 | 普通全局读指令 M | 0 | **0** | 0 |
|  | 全局读请求 M | 16.777 | **16.777** | 16.777 |
|  | 全局读扇区 M | 285.213 | **285.213** | 285.213 |
|  | 全局读扇区/请求 | 17.00 | **17.00** | 17.00 |
| 异步搬运 | LDGSTS 经 L1 M | 0 | **0** | 0 |
|  | LDGSTS 绕 L1 M | 16.777 | **16.777** | 16.777 |
|  | LDGSTS 扇区/请求 | 20.00 | **20.00** | 20.00 |
| 缓存与显存 | L2 命中 % | 70.49 | **70.16** | 70.50 |
|  | DRAM 读 GB | 3.596 | **3.617** | 3.602 |
| 共享内存 | 共享写指令 M | 0 | **0** | 0 |
|  | LDSM 指令 M | 67.109 | **67.109** | 67.109 |
| PC 采样 | long_scoreboard % | 0.98 | **0.90** | 2.37 |
|  | short_scoreboard % | 10.38 | **8.21** | 10.49 |
|  | mio_throttle % | 7.61 | **7.59** | 6.81 |
|  | math_pipe_throttle % | 50.29 | **55.59** | 55.62 |
|  | barrier % | 19.18 | **17.34** | 15.45 |

<details>
<summary>4 个对照 · 分支关系、独立计时和同口径 NCU 指标</summary>

| 列 | 对照 | 直接父版 | 随机 ms | 稳定加速 |
| --- | --- | --- | ---: | ---: |
| A | [l2_prefetch](../../../../src/legacy/shared/experiments/l2_prefetch.hpp) | cp_async_cg | 6.41160 | 未通过 |
| B | [double_buffer_ca](../../../../src/legacy/shared/experiments/double_buffer_ca.hpp) | cp_async | 6.52394 | 未通过 |
| C | [multistage_ca](../../../../src/legacy/shared/experiments/multistage_ca.hpp) | double_buffer_ca | 6.38913 | 通过 |
| D | [cp_async](../../../../src/legacy/shared/pipeline/cp_async.hpp) | smem_swizzle | 6.35543 | 通过 |

| 类别 | 指标 | 本版 | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 计算 | HMMA % | **88.05** | 89.76 | 87.98 | 89.82 | 90.76 |
|  | 总指令 M | **429.97** | 307.12 | 476.23 | 429.97 | 307.12 |
| 资源与调度 | 寄存器/线程 | **76** | 80 | 76 | 76 | 80 |
|  | 共享 KiB/CTA | **49.5** | 16.5 | 33 | 49.5 | 16.5 |
|  | 实测占用 % | **36.25** | 36.22 | 36.45 | 36.27 | 36.21 |
|  | 可发射 warp/SMSP | **0.355** | 0.205 | 0.320 | 0.354 | 0.210 |
|  | 发射活跃 % | **12.10** | 8.81 | 13.38 | 12.32 | 8.90 |
| 全局访存 | 普通全局读指令 M | **0** | 0 | 0 | 0 | 0 |
|  | 全局读请求 M | **16.777** | 16.777 | 16.777 | 16.777 | 16.777 |
|  | 全局读扇区 M | **285.213** | 285.213 | 268.435 | 268.435 | 268.435 |
|  | 全局读扇区/请求 | **17.00** | 17.00 | 16.00 | 16.00 | 16.00 |
| 异步搬运 | LDGSTS 经 L1 M | **0** | 0 | 16.777 | 16.777 | 16.777 |
|  | LDGSTS 绕 L1 M | **16.777** | 16.777 | 0 | 0 | 0 |
|  | LDGSTS 扇区/请求 | **20.00** | 20.00 | 16.00 | 16.00 | 16.00 |
| 缓存与显存 | L2 命中 % | **70.16** | 70.50 | 48.40 | 47.89 | 48.48 |
|  | DRAM 读 GB | **3.617** | 3.598 | 3.618 | 3.664 | 3.599 |
| 共享内存 | 共享写指令 M | **0** | 0 | 0 | 0 | 0 |
|  | LDSM 指令 M | **67.109** | 67.109 | 67.109 | 67.109 | 67.109 |
| PC 采样 | long_scoreboard % | **0.90** | 17.20 | 0.96 | 0.74 | 17.51 |
|  | short_scoreboard % | **8.21** | 2.50 | 12.34 | 11.98 | 2.89 |
|  | mio_throttle % | **7.59** | 2.57 | 6.27 | 6.05 | 2.08 |
|  | math_pipe_throttle % | **55.59** | 51.05 | 49.86 | 54.28 | 52.65 |
|  | barrier % | **17.34** | 18.53 | 18.87 | 16.59 | 16.73 |

</details>

<details>
<summary>采样位置、静态指令与复现 · KDA 118/123</summary>

目标 grid 64×32×1，block 256×1×1。随机范围取三轮共 21 个批均值的最小到最大值。热点行号来自拆分前的采样快照，正文链接指向当前源码。

静态 SASS 计数选摘为 HMMA.16816.F16 × 96、LDSM × 48、LDGSTS × 12、LDGDEPBAR × 3、DEPBAR.LE × 3。循环展开会影响静态条数。

本地原始报告为 `codex-output/sm80/evidence/ncu/v12.full.ncu-rep`。KDA 目录为 `codex-output/sm80-stages/kda/`，标签为 `multistage_pipeline`。见[采集参数、缺项和校验](../../reports.md#reproduce)。

</details>
