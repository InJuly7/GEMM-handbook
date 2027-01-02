# FP16 单文件复测

[主线及加速比](../../../mainline/report/README.md) / [对照](../controls/README.md) / [还原路径](../restore/README.md) / [批均值和指标](measurements.json)

10 个归档中间版, 9 个对照和 35 个还原实验共享 [benchmark.hpp](../../../benchmark.hpp) 和 [packed.hpp](../../../packed.hpp). 仍只需 CUDA SDK 和标准库. 从仓库根目录编译 [stream_k.cu](../../src/intermediate/stream_k.cu) 的示例见下. 单独导出请用[复现说明](../../../README.md)中的 materialize.py.

```bash
cd gemm/fp16/experiments/src/intermediate
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a stream_k.cu -lcublas -o bench
./bench
```

下文的单文件采样对应提取前版本. 当前 54 个程序在各自的 main 中用 Lambda 显式启动, GEMM 指令编码与采样版一致, [迁移清单](../../../tools/driver_manifest.json)保留对应关系.

入口名采用 `gemm_fp16_<文件名去掉 .cu>`。例如 `stream_k.cu` 的入口为 `gemm_fp16_stream_k`，可在 NCU 中按策略名查找。实验保留文件名前缀，便于区分不同阶段的同类策略。

用 Tensor Map 的版本还链接 `-lcuda`. 在 H20-3e 上用 CUDA 12.8 和驱动 580.105.08 验证. 本页保留预排分支历史, 单项初测不代表独立复测.

## 主线衔接

[现行主线](../../../mainline/README.md)从 next_a 继续使用行主序 B. mma_prepacked 在 cp 批排第一, [对 next_a 单独配对](../mainline/mma_prepacked.md)为 0.850x, 换输入仍回退. 下表 cp 和 confirm 保留原分支内部四步, 五版相对 next_a 的直接计时见[重新筛选](../reselection/README.md).

## 来源与测量边界

历史 NCU 采样中的 `audit.kernel` 保留采集时的函数名 `humming`。入口更名后，54 个单文件均在 H20 上重新编译并校验，目标指令编码与单文件采样版逐字节一致。

54 个目标函数的指令编码均与改写前不同. [原始顺序](../intermediate/README.md)和[初筛](../mainline/validation.md)中的 Humming 数据只描述改写前的模板版. 现行报告使用重新采集的批均值和 NCU, 不混用模板版测量. 采样后整理宏名、注释、缩进和编译器的无效分支警告. 每份发布源码在单文件目录重编, 与采样版逐个核对目标函数完整指令编码并再次运行校验.

| 批次 | H20 卡号 | 使用范围 |
|---|---:|---|
| cp | 0 | 10 中间版 + 9 对照 |
| restore | 1 | 35 个还原实验中使用 25 个, 其余 10 个以 reg 为准 |
| reg | 3 | h09_roles 至 h12_stream 和 x01 至 x04. 同批重测 h08_tma_c 作为 h09_roles 的直接基线 |
| confirm | 2 | 原分支 5 版换种子重编, 4 步独立复测 |

每个比较只用同一批次, 例如 h08_tma_c 到 x05_bounds 用 restore, 到 h09_roles 用 reg. 计时前后逐项核对 cuBLAS FP32 累加, 小整数完全相等, 随机相对 L2 上限 0.02, 检查锁复位. 常规种子 0x12345678 和 0x9abcdef0, 复测种子 0x76ab2953 和 0xf314bc8f. 每个进程 CUDA Event 预热 5 次, 7 批各 3 次. 正逆序的 14 批合并中位数为展示耗时. G 为两序节时率的均值, 加速比为 1 / (1 - G).

N 取两版各自 A/A 逆序中位数与正序中位数之比偏离 1 的最大绝对值. 主测两序均须超过 N, G 至少 max(1%, 2N), 保护输入按自身噪声检查回退. [生成器](../../../tools/standalone_report.py)校验快照 SHA-256, 从批均值逐步调用准入规则. 当时四步配对的结果只描述原分支.

## 复核

仓库根目录下的本机产物为 `codex-output/fp16-standalone-WvhoEaY7/`. 改写前的源码、报告和脚本在 `before/`. 原始证据在 `raw/`.

- 正常计时见 `<批次>/logs/<ID>.<序>.log`, 顺序与设备见 `order.log` 和 `env.csv`. 发布版构建见 `release/build/`, 最终运行见 `smoke0` 至 `smoke3`. SASS 摘要按 [sass](../../../tools/report.py) 提取目标函数所有十六进制指令字并顺序拼接后计算 SHA-256.
- NCU 2025.1.1 单独采集均匀随机的第 6 次匹配 launch, kernel replay, base 时钟, 每轮清缓存. 每个 ID 对应 `entries[ID].profile` 指定的 `ncu*/<ID>.ncu-rep` 和同名前缀的 `ncu*-kda/`. 10 个分工版本只用 ncu6. 每次 2133 项原始指标, KDA 预设 118 项有效, 5 项不可用. PC 等待占比以全部 PC 样本为分母.
- 早期构建中 8 个非对称预算版本的 setmaxnreg 被编译器忽略. 分离生产与消费循环后重采整个分工分支. [机器码校验](../../../tools/standalone.py)检查两条 USETMAXREG 和实际预算, 对照为 128/128, 非对称为 24/232. h12_stream 另核对 TMA reduce.add 的动态指令数 155.
