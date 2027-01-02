# SM80 · register_double_buffer · 寄存器双缓冲

[全部报告](../../reports.md) · [源码](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp) · [本章实测](../results.md) · [上一版 single_register_buffer](single_register_buffer.md) · [下一版 leetcuda_hgemm](leetcuda_hgemm.md)

## 建议的优化方向 · 分别验证 MMA 遍历、CTA 复用和写回

**本版指标**　长依赖 0.19%，短依赖 0.96%，math_pipe_throttle 占 84.33%，HMMA 已达 92.32%。先检查 [相邻 MMA 的操作数顺序](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L209)。另有两个独立线索，DRAM 仍读 3.622 GB，[C 写回](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L388)使用 4.190 M 扇区，约为紧排下限的两倍。

**改哪里**　先在 [warp_swizzle](../../../../src/legacy/shared/experiments/warp_swizzle.hpp#L209) 让奇数行反向，上一行最后一列和下一行第一列用同一 B 片段。然后固定遍历顺序，分别改 CTA 映射和写回。避免一次性打开原版全部开关。

**验证标准**　蛇形遍历若改善发射，应在 LDSM 数不变时提高 HMMA。列分条应提高 L2 命中并少读 DRAM。写回应减少扇区或写指令开销。计算吞吐已高，预计单项收益小。

**实验回看**　蛇形遍历把 HMMA 提到 92.54%，随机两轮降幅 0.277%、0.257% 均未超过 0.290% 噪声。仅分条后的聚合写回通过配对，约省 0.22%。[原版](leetcuda_hgemm.md) 用作最终核对。

### 其他对照实验的设计依据

| 直接父版 → 对照 | 为什么测、预期改变什么 | 实测与判断 |
| --- | --- | --- |
| warp_swizzle → [block_swizzle](../../../../src/legacy/shared/experiments/block_swizzle.hpp#L37) | L2 命中 69.90%，DRAM 读 3.619 GB。按 2048 列分条，缩短 B 重用距离。 | L2 达 87.27%，DRAM 降到 1.295 GB，HMMA 却从 92.54% 降至 92.32%，未加速。 |
| block_swizzle → [collective_store](../../../../src/legacy/shared/experiments/collective_store.hpp#L391) | 写扇区 4.197 M，约为紧排下限两倍。四个 lane 汇聚写 16 B，查扇区能否下降。 | 写扇区仍为 4.199 M，整核节时约 0.22%。计时通过，减少扇区的假设未获支持。 |
| warp_swizzle → [warp_collective_store](../../../../src/legacy/shared/experiments/warp_collective_store.hpp#L391) | 未分条也有 4.203 M 写扇区。直接做同样的聚合写回，检验收益是否依赖父版。 | 扇区仍有 4.191 M，耗时 6.19383 → 6.20356 ms，收益没有复现。 |
| collective_store → [register_reuse](../../../../src/legacy/shared/experiments/register_reuse.hpp#L393) | 聚合写回让寄存器从 93 增至 96。复用已失效的 RA，检查分配量能否回落。 | 仍为 96，未稳定加速。与原版 SASS 相同，保留作还原验证。 |
| warp_swizzle → [warp_no_prefetch_hint](../../../../src/legacy/shared/experiments/warp_no_prefetch_hint.hpp#L90) | LDGSTS 每请求计 20 个扇区，长依赖仅 0.18%。去掉提示，查额外流量是否减少。 | 仍为 20，DRAM 仍读 3.619 GB，未稳定加速。 |
| warp_no_prefetch_hint → [warp_async_ca](../../../../src/legacy/shared/experiments/warp_async_ca.hpp#L90) | 去提示后仍计 20 扇区/请求。换回 .ca，检验能否接近 16，并改善 HMMA。 | 降到 16，HMMA 却从 92.52% 降至 92.29%，未稳定加速。 |

## 本版改动与证据

**给片段增加一套寄存器，整核节时 6.69%。占用下降与吞吐上升同时出现。**

随机输入 **6.21168 ms · 88.50 TFLOP/s**，范围 6.20751–6.22971 ms。相对 single_register_buffer 为 **1.0717×**，耗时下降 6.69%，通过双输入判定。

H20-3e · M×N×K = 4096×8192×8192 · FP16 输入、累加和输出 · A、B、C 行主序。全量对照 cuBLAS FP32，小整数完全一致，均匀随机最大相对 L2 为 0.3318%（限 2%）。

[两套 RA、RB](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L112)先预装第一片。[装下一片](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L189)时保留当前操作数，[计算](../../../../src/legacy/shared/pipeline/register_double_buffer.hpp#L210)消费另一套，随后异或索引。三级共享仍负责跨 tile 搬运，两层缓冲解决不同的等待。

寄存器从 76 增到 93，占用从 36.37% 降到 24.51%。短依赖 10.49% → 0.96%，barrier 15.45% → 2.00%，HMMA 86.14% → 92.32%。下一页是原版，分支才隔离了中间变化。

热点行 `v13.cu:323` 占可定位样本的 50.1%，其中 `math_pipe_throttle` 有 193,844 个样本。

## 相邻实测

| 位置 | 版本 | 整数 ms | 随机 ms | 随机 TFLOP/s |
| --- | --- | ---: | ---: | ---: |
| 上一版 | single_register_buffer | 6.65677 | 6.65686 | 82.58 |
| 本版 | register_double_buffer | 6.20988 | 6.21168 | 88.50 |
| 下一版 | leetcuda_hgemm | 6.19095 | 6.19349 | 88.76 |

## NCU 分解

[指标原名、单位与分母](../../reports.md#metrics) · M 为百万，PC 采样占比不能直接换算成整核收益。

| 类别 | 指标 | 上一版 | 本版 | 下一版 |
| --- | --- | ---: | ---: | ---: |
| 计算 | HMMA % | 86.14 | **92.32** | 92.59 |
|  | 总指令 M | 402.03 | **459.33** | 462.36 |
| 资源与调度 | 寄存器/线程 | 76 | **93** | 96 |
|  | 共享 KiB/CTA | 49.5 | **49.5** | 49.5 |
|  | 实测占用 % | 36.37 | **24.51** | 24.52 |
|  | 可发射 warp/SMSP | 0.275 | **0.250** | 0.245 |
|  | 发射活跃 % | 11.07 | **13.56** | 13.69 |
|  | SM 活跃极差 % | 3.80 | **3.78** | 3.77 |
| 全局访存 | 普通全局读指令 M | 0 | **0** | 0 |
|  | 全局读请求 M | 16.777 | **16.777** | 16.777 |
|  | 全局读扇区 M | 285.213 | **285.213** | 285.213 |
|  | 全局读扇区/请求 | 17.00 | **17.00** | 17.00 |
|  | 全局写请求 M | 0.524 | **0.524** | 0.524 |
|  | 全局写扇区 M | 4.196 | **4.190** | 4.185 |
|  | 全局写扇区/请求 | 8.00 | **7.99** | 7.98 |
| 异步搬运 | LDGSTS 经 L1 M | 0 | **0** | 0 |
|  | LDGSTS 绕 L1 M | 16.777 | **16.777** | 16.777 |
|  | LDGSTS 扇区/请求 | 20.00 | **20.00** | 20.00 |
| 缓存与显存 | L2 命中 % | 70.50 | **69.81** | 87.40 |
|  | DRAM 读 GB | 3.602 | **3.622** | 1.292 |
| 共享内存 | 共享写指令 M | 0 | **0** | 0 |
|  | LDSM 指令 M | 67.109 | **67.109** | 67.109 |
| PC 采样 | long_scoreboard % | 2.37 | **0.19** | 0.14 |
|  | short_scoreboard % | 10.49 | **0.96** | 0.12 |
|  | mio_throttle % | 6.81 | **0.32** | 0.30 |
|  | math_pipe_throttle % | 55.62 | **84.33** | 81.33 |
|  | barrier % | 15.45 | **2.00** | 7.38 |

<details>
<summary>7 个对照 · 分支关系、独立计时和同口径 NCU 指标</summary>

| 列 | 对照 | 直接父版 | 随机 ms | 稳定加速 |
| --- | --- | --- | ---: | ---: |
| A | [warp_swizzle](../../../../src/legacy/shared/experiments/warp_swizzle.hpp) | register_double_buffer | 6.19383 | 未通过 |
| B | [block_swizzle](../../../../src/legacy/shared/experiments/block_swizzle.hpp) | warp_swizzle | 6.20719 | 未通过 |
| C | [collective_store](../../../../src/legacy/shared/experiments/collective_store.hpp) | block_swizzle | 6.19372 | 通过 |
| D | [register_reuse](../../../../src/legacy/shared/experiments/register_reuse.hpp) | collective_store | 6.18960 | 未通过 |

| 类别 | 指标 | 本版 | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 计算 | HMMA % | **92.32** | 92.54 | 92.32 | 92.58 | 92.59 |
|  | 总指令 M | **459.33** | 459.33 | 455.39 | 462.36 | 462.36 |
| 资源与调度 | 寄存器/线程 | **93** | 93 | 93 | 96 | 96 |
|  | 共享 KiB/CTA | **49.5** | 49.5 | 49.5 | 49.5 | 49.5 |
|  | 实测占用 % | **24.51** | 24.53 | 24.51 | 24.52 | 24.52 |
|  | 可发射 warp/SMSP | **0.250** | 0.249 | 0.247 | 0.245 | 0.245 |
|  | 发射活跃 % | **13.56** | 13.60 | 13.45 | 13.69 | 13.69 |
|  | SM 活跃极差 % | **3.78** | 3.78 | 3.74 | 3.78 | 3.76 |
| 全局访存 | 普通全局读指令 M | **0** | 0 | 0 | 0 | 0 |
|  | 全局读请求 M | **16.777** | 16.777 | 16.777 | 16.777 | 16.777 |
|  | 全局读扇区 M | **285.213** | 285.213 | 285.213 | 285.213 | 285.213 |
|  | 全局读扇区/请求 | **17.00** | 17.00 | 17.00 | 17.00 | 17.00 |
|  | 全局写请求 M | **0.524** | 0.524 | 0.524 | 0.524 | 0.524 |
|  | 全局写扇区 M | **4.190** | 4.203 | 4.197 | 4.199 | 4.188 |
|  | 全局写扇区/请求 | **7.99** | 8.02 | 8.01 | 8.01 | 7.99 |
| 异步搬运 | LDGSTS 经 L1 M | **0** | 0 | 0 | 0 | 0 |
|  | LDGSTS 绕 L1 M | **16.777** | 16.777 | 16.777 | 16.777 | 16.777 |
|  | LDGSTS 扇区/请求 | **20.00** | 20.00 | 20.00 | 20.00 | 20.00 |
| 缓存与显存 | L2 命中 % | **69.81** | 69.90 | 87.27 | 87.53 | 87.40 |
|  | DRAM 读 GB | **3.622** | 3.619 | 1.295 | 1.292 | 1.292 |
| 共享内存 | 共享写指令 M | **0** | 0 | 0 | 0 | 0 |
|  | LDSM 指令 M | **67.109** | 67.109 | 67.109 | 67.109 | 67.109 |
| PC 采样 | long_scoreboard % | **0.19** | 0.18 | 0.18 | 0.15 | 0.14 |
|  | short_scoreboard % | **0.96** | 1.39 | 1.71 | 0.11 | 0.11 |
|  | mio_throttle % | **0.32** | 0.41 | 0.23 | 0.30 | 0.32 |
|  | math_pipe_throttle % | **84.33** | 83.72 | 85.51 | 81.46 | 81.35 |
|  | barrier % | **2.00** | 2.21 | 0.67 | 7.17 | 7.27 |

| 列 | 对照 | 直接父版 | 随机 ms | 稳定加速 |
| --- | --- | --- | ---: | ---: |
| E | [warp_collective_store](../../../../src/legacy/shared/experiments/warp_collective_store.hpp) | warp_swizzle | 6.20356 | 未通过 |
| F | [warp_no_prefetch_hint](../../../../src/legacy/shared/experiments/warp_no_prefetch_hint.hpp) | warp_swizzle | 6.19496 | 未通过 |
| G | [warp_async_ca](../../../../src/legacy/shared/experiments/warp_async_ca.hpp) | warp_no_prefetch_hint | 6.21492 | 未通过 |

| 类别 | 指标 | 本版 | E | F | G |
| --- | --- | ---: | ---: | ---: | ---: |
| 计算 | HMMA % | **92.32** | 92.59 | 92.52 | 92.29 |
|  | 总指令 M | **459.33** | 461.98 | 459.33 | 459.33 |
| 资源与调度 | 寄存器/线程 | **93** | 96 | 93 | 93 |
|  | 共享 KiB/CTA | **49.5** | 49.5 | 49.5 | 49.5 |
|  | 实测占用 % | **24.51** | 24.58 | 24.53 | 24.53 |
|  | 可发射 warp/SMSP | **0.250** | 0.242 | 0.249 | 0.246 |
|  | 发射活跃 % | **13.56** | 13.68 | 13.60 | 13.55 |
|  | SM 活跃极差 % | **3.78** | 3.77 | 3.80 | 3.81 |
| 全局访存 | 普通全局读指令 M | **0** | 0 | 0 | 0 |
|  | 全局读请求 M | **16.777** | 16.777 | 16.777 | 16.777 |
|  | 全局读扇区 M | **285.213** | 285.213 | 285.213 | 268.435 |
|  | 全局读扇区/请求 | **17.00** | 17.00 | 17.00 | 16.00 |
|  | 全局写请求 M | **0.524** | 0.524 | 0.524 | 0.524 |
|  | 全局写扇区 M | **4.190** | 4.191 | 4.201 | 4.201 |
|  | 全局写扇区/请求 | **7.99** | 7.99 | 8.01 | 8.01 |
| 异步搬运 | LDGSTS 经 L1 M | **0** | 0 | 0 | 16.777 |
|  | LDGSTS 绕 L1 M | **16.777** | 16.777 | 16.777 | 0 |
|  | LDGSTS 扇区/请求 | **20.00** | 20.00 | 20.00 | 16.00 |
| 缓存与显存 | L2 命中 % | **69.81** | 70.06 | 61.43 | 47.25 |
|  | DRAM 读 GB | **3.622** | 3.629 | 3.619 | 3.618 |
| 共享内存 | 共享写指令 M | **0** | 0 | 0 | 0 |
|  | LDSM 指令 M | **67.109** | 67.109 | 67.109 | 67.109 |
| PC 采样 | long_scoreboard % | **0.19** | 0.15 | 0.18 | 0.19 |
|  | short_scoreboard % | **0.96** | 0.13 | 1.37 | 2.54 |
|  | mio_throttle % | **0.32** | 0.28 | 0.41 | 0.71 |
|  | math_pipe_throttle % | **84.33** | 79.56 | 83.71 | 81.69 |
|  | barrier % | **2.00** | 9.25 | 2.21 | 2.83 |

</details>

<details>
<summary>采样位置、静态指令与复现 · KDA 118/123</summary>

目标 grid 64×32×1，block 256×1×1。随机范围取三轮共 21 个批均值的最小到最大值。热点行号来自拆分前的采样快照，正文链接指向当前源码。

静态 SASS 计数选摘为 HMMA.16816.F16 × 96、LDSM × 48、LDGSTS × 12、LDGDEPBAR × 3、DEPBAR.LE × 3。循环展开会影响静态条数。

本地原始报告为 `codex-output/sm80/evidence/ncu/v13.full.ncu-rep`。KDA 目录为 `codex-output/sm80-stages/kda/`，标签为 `register_double_buffer`。见[采集参数、缺项和校验](../../reports.md#reproduce)。

</details>
