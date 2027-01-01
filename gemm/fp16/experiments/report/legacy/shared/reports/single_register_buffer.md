# SM80 · single_register_buffer · 单套寄存器片段

[全部报告](../../reports.md) · [源码](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp) · [本章实测](../results.md) · [上一版 multistage_pipeline](multistage_pipeline.md) · [下一版 register_double_buffer](register_double_buffer.md)

## 建议的优化方向 · 双套 RA、RB 交替，提前一片加载

**本版指标**　两处 HMMA 行合计有 46,420 个 short_scoreboard 样本。当前 [读写索引都为 0](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L105)，下一片装载会覆盖本片，所以每次都要先装完再消费。三级共享能提前搬入数据，无法解除这处寄存器覆盖约束。

**改哪里**　把 [片段读取](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L151)和 [HMMA](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L172) 交错。序言预装片段 0，稳态装片段 1 时保留片段 0 计算，随后交换索引，末片排空。固定共享级数、K 分块、缓存策略和写回。

**验证标准**　目标是短依赖低于单套版、HMMA 高于 86.14%，而 LDSM 保持 67.109 M。双套会多占寄存器，需用发射活跃和整核时间判断是否值得。预计收益中等。

**实验回看**　[register_double_buffer](register_double_buffer.md) 短依赖降到 0.96%，屏障降到 2.00%，HMMA 达 92.32%。寄存器 76 → 93，占用下降，但发射活跃从 11.07% 升到 13.56%，整核节时 6.69%。

## 本版改动与证据

**这里重建上游循环，作为双寄存器实验的基线。与上一页的 0.144 ms 差距混有循环变化。**

随机输入 **6.65686 ms · 82.58 TFLOP/s**，范围 6.65138–6.66271 ms。重设基线。

H20-3e · M×N×K = 4096×8192×8192 · FP16 输入、累加和输出 · A、B、C 行主序。全量对照 cuBLAS FP32，小整数完全一致，均匀随机最大相对 L2 为 0.3318%（限 2%）。

[RA 和 RB](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L105)各只有一套，读写索引都为 0。每个 K=16 片段先执行 [LDSM](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L151) 再由 [HMMA](../../../../src/legacy/shared/pipeline/single_register_buffer.hpp#L172) 消费，下一片覆盖同一套寄存器。三级共享、填充和 XOR 保留。

相比前页，总指令降到 402.03 M，但可发射 warp 从 0.355 降到 0.275，短依赖上升至 10.49%。本页无直接父版，下一步才是配对实验。

热点行 `v12r.cu:284` 占可定位样本的 39.0%，其中 `math_pipe_throttle` 有 124,191 个样本。

## 相邻实测

| 位置 | 版本 | 整数 ms | 随机 ms | 随机 TFLOP/s |
| --- | --- | ---: | ---: | ---: |
| 上一版 | multistage_pipeline | 6.51153 | 6.51313 | 84.41 |
| 本版 | single_register_buffer | 6.65677 | 6.65686 | 82.58 |
| 下一版 | register_double_buffer | 6.20988 | 6.21168 | 88.50 |

## NCU 分解

[指标原名、单位与分母](../../reports.md#metrics) · M 为百万，PC 采样占比不能直接换算成整核收益。

| 类别 | 指标 | 上一版 | 本版 | 下一版 |
| --- | --- | ---: | ---: | ---: |
| 计算 | HMMA % | 88.05 | **86.14** | 92.32 |
|  | 总指令 M | 429.97 | **402.03** | 459.33 |
| 资源与调度 | 寄存器/线程 | 76 | **76** | 93 |
|  | 共享 KiB/CTA | 49.5 | **49.5** | 49.5 |
|  | 实测占用 % | 36.25 | **36.37** | 24.51 |
|  | 可发射 warp/SMSP | 0.355 | **0.275** | 0.250 |
|  | 发射活跃 % | 12.10 | **11.07** | 13.56 |
| 全局访存 | 普通全局读指令 M | 0 | **0** | 0 |
|  | 全局读请求 M | 16.777 | **16.777** | 16.777 |
|  | 全局读扇区 M | 285.213 | **285.213** | 285.213 |
|  | 全局读扇区/请求 | 17.00 | **17.00** | 17.00 |
| 异步搬运 | LDGSTS 经 L1 M | 0 | **0** | 0 |
|  | LDGSTS 绕 L1 M | 16.777 | **16.777** | 16.777 |
|  | LDGSTS 扇区/请求 | 20.00 | **20.00** | 20.00 |
| 缓存与显存 | L2 命中 % | 70.16 | **70.50** | 69.81 |
|  | DRAM 读 GB | 3.617 | **3.602** | 3.622 |
| 共享内存 | 共享写指令 M | 0 | **0** | 0 |
|  | LDSM 指令 M | 67.109 | **67.109** | 67.109 |
| PC 采样 | long_scoreboard % | 0.90 | **2.37** | 0.19 |
|  | short_scoreboard % | 8.21 | **10.49** | 0.96 |
|  | mio_throttle % | 7.59 | **6.81** | 0.32 |
|  | math_pipe_throttle % | 55.59 | **55.62** | 84.33 |
|  | barrier % | 17.34 | **15.45** | 2.00 |

<details>
<summary>采样位置、静态指令与复现 · KDA 118/123</summary>

目标 grid 64×32×1，block 256×1×1。随机范围取三轮共 21 个批均值的最小到最大值。热点行号来自拆分前的采样快照，正文链接指向当前源码。

静态 SASS 计数选摘为 HMMA.16816.F16 × 96、LDSM × 48、LDGSTS × 12、LDGDEPBAR × 3、DEPBAR.LE × 3。循环展开会影响静态条数。

本地原始报告为 `codex-output/sm80/evidence/ncu/v12r.full.ncu-rep`。KDA 目录为 `codex-output/sm80-stages/kda/`，标签为 `single_register_buffer`。见[采集参数、缺项和校验](../../reports.md#reproduce)。

</details>
