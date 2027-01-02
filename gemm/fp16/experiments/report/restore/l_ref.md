# 原版还原 · l_ref

**未经算法改动的 LeetCUDA 原始特化**

[路线表](README.md) · [本版代码](../../src/restore/l_ref.cu#L105) · [思路来源 · LeetCUDA](https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L180) · [测试口径](../../../README.md)

**原版参照**　随机输入 6.1920 ms，88.78 TFLOP/s。

策略 `reference`，实验项 `reference`。原始模板与还原终点同形状，检查是否仍有指令调度差距。

## 终点核对

对照 [原始特化](l_ref.md) 与 [逐步还原版](l29_copy_order.md)。两者的差距包含代码组织和指令调度，不归给最后一次拷贝顺序变更。

## 相邻实测

H20-3e，M×N×K 为 4096×8192×8192。FP16 输入、累加和输出。只计 GEMM，预排 B 与参考计算在计时外。下表为两轮 14 个样本的中位数及范围。全量对照 cuBLAS FP32 累加，整数输入误差均为零。

| 版本 | 整数 ms | 均匀随机 ms | 随机 TFLOP/s | 最大相对 L2 |
|---|---:|---:|---:|---:|
| [l_ref](l_ref.md) | 6.1914 [6.1879, 6.1930] | 6.1920 [6.1884, 6.1951] | 88.78 | 0.003318 |
| [l29_copy_order](l29_copy_order.md) | 6.1311 [6.1296, 6.1326] | 6.1321 [6.1287, 6.1347] | 89.65 | 0.003318 |

## NCU 分解

采样时最热源行 `l_ref.cu:300` 占 208000/412260 个 PC 样本，其中 `math_pipe_throttle` 有 191768 个。采样位置包含编译器行号映射和等待，不能直接解释为该行可节省的时间。

目标函数静态 SASS 摘要为 HMMA ×96、LDGDEPBAR ×3、LDGSTS ×12、LDSM ×48、SHFL ×96、STG ×32。下表来自动态计数器。

| [指标定义](../../../mainline/report/metrics.md) | l_ref | l29_copy_order |
|---|---:|---:|
| 动态 warp 指令 M | **462.356** | 462.176 |
| 活跃 warp 占比 % | **24.519** | 24.521 |
| 寄存器/线程 | **96** | 100 |
| 动态共享 KiB/CTA | **49.5** | 49.5 |
| HMMA FP16 峰值比 % | **92.605** | 93.506 |
| 共享读冲突 M | **0.037** | 0.032 |
| 共享写冲突 M | **0** | 0 |
| LDGSTS 经 L1 M | **0** | 0 |
| LDGSTS 绕 L1 M | **16.777** | 16.777 |
| DRAM 读 GB | **1.292** | 1.295 |
| L2 命中 % | **87.508** | 87.466 |
| ALU 活跃 % | **5.625** | 3.985 |
| SM 活跃极差 % | **3.77** | 3.761 |
| 普通全局读 M | **0** | 0 |
| 普通全局写 M | **0.524** | 0.524 |
| 普通共享读 M | **0** | 0 |
| 普通共享写 M | **0** | 0 |
| local 读写扇区 | **0** | 0 |
| 全局读扇区 M | **285.213** | 285.213 |
| 全局写扇区 M | **4.189** | 4.187 |
| 长依赖 PC % | **0.149** | 0.14 |
| 短依赖 PC % | **0.112** | 0.922 |
| 计算限流 PC % | **81.3** | 75.453 |
| 屏障 PC % | **7.317** | 12.372 |

## 复现与覆盖

运行 `OUT=codex-output/fp16-$(date +%s) bash gemm/fp16/tools/run.sh leet_experiments gemm/fp16/experiments/src/restore/l_ref.cu`。目标 grid 共 2048 CTA，每 CTA 256 线程。KDA 118/123，原始指标 2133。本地采集在 `codex-output/fp16/leet_experiments/l_ref.ncu-rep`，同名目录保存四轮日志和 SASS。

源码 SHA-256 为 `e66120298d9fb074a681220f7725bc4f4915ba6a3381840a0e275377737138b9`。

文件头、启动说明和公共驱动已更新. [提取前后指纹](../../../tools/driver_manifest.json)核对通过, 采样 SHA-256 `1339879d195ba4972f11a786e5d4ca32ea0eb37a8bc7b2584707dcd8920bef3e`。
