# MXFP4 权重如何进入 FP8 GEMM

[返回手册](../../README.md) / [主线源码](mainline/README.md) / [逐版报告](mainline/report/README.md)

**先读三个文件开头的 `decode`.** [scalar](mainline/scalar.cu#L11) 逐个还原浮点数, [bits](mainline/bits.cu#L11) 直接拼 E4M3 编码, [prmt](mainline/prmt.cu#L11) 一次查出四个字节. 三版共用相同的输入、符号重排和输出寄存器布局.

在 H20-3e 上, 历史 `mixed` 整核耗时从 **5388.65 us 降到 2072.37 us**, 有效计算吞吐从 102.02 提升到 265.28 TFLOP/s. 两步对各自基线的配对加速比分别为 **1.328x** 和 **1.959x**. 同批 Humming 原版 为 2071.23 us. `dp4a` 相对 prmt 的整核节时只有 0.274%, 留作对照.

## 两种计时范围

| 入口 | 计时包含 | 用途 |
|---|---|---|
| 历史 JIT 整核 | `humming` 读取预排权重, 在寄存器内解码, 乘加并写回 FP16 | 评估对实际 GEMM 的影响 |
| [独立解码](mainline/prmt.cu#L45) | `transform_b` 读取片段及展开的指数, 写回两行 FP8 结果 | 单独检查解码逻辑和机器指令 |

每份 `.cu` 顶部引入 [benchmark.hpp](benchmark.hpp), 底部 `main` 用 Lambda 明示启动. JIT 定义 `HUMMING_EMBED`, 只把 `decode` 接到 [WGMMA 的取数路径](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/mma/wgmma.cuh#L86). 整核没有独立版的 64 MiB 中间写回, 两种耗时不能相减来估算解码占比.

## 从权重到寄存器

1. [分发](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/kernel/humming.py#L771) 在 `4096 <= M < 4224` 选中 CTA 88x256x128, WarpShape 88x32x128, 4 级流水, 1 CTA/SM. 固定 M=4096, N=K=8192, TMA, WGMMA RS, FP32 累加, 关闭 Stream-K.
2. B 的逻辑形状为 [N,K], 沿 K 每 32 个 E2M1 权重共享一个 E8M0 尺度. [预处理](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/transform.py#L343)把负零[归一化](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/kernel/process_mxfp4.cuh#L56), 再按[模式 2](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/transform.py#L737)重排符号. 每个 32 位字含 8 个三位幅值, 前四个数的符号位为 3/11/19/27, 后四个为 7/15/23/31.
3. 设原始尺度字节为 b. 本章跨度不超过 11, `e = b - min(b) + 1` 落在 [1,12]. [片段解码](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/datatype/dequant_fused.cuh#L57)每次读 4 个权重字和 4 个指数, 生成 8 个寄存器. 每 4 个寄存器交换中间两个以适配 RS.
4. 内部 FP8 值等于 `E2M1 * 2^(e-6)`. [张量尺度](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/transform.py#L391)为 `2^(min(b)-128)`, [输出补偿](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/arith/epilogue_arith.cuh#L72)再乘 `2^6`, 还原 `E2M1 * 2^(b-127)`. 更宽的尺度跨度涉及重定标, 本轮未覆盖.

## 验证口径

- **输入** 历史种子 1729. `unit` 使用正负 1 和 b=127. `mixed` 将 A 从 [-1,1) 量化为 E4M3, B 从 16 种编码均匀抽取, b 从 116 到 127 均匀抽取. 整核用 PyTorch 生成矩阵, 独立版用 xorshift32 生成同分布的权重片段.
- **正确性** 独立版对照主机浮点表和 CUDA FP8 转换, 逐字节校验 67,108,864 字节. 整核以未重排权重和禁用 TF32 的 FP32 矩阵乘法为参考, 同时要求计时前后全部 33,554,432 个 FP16 输出与上游逐位一致. `unit` 误差为 0. `mixed` 上游相对 L2 为 0.00188028, 最大绝对误差 1.68178, 超出初测的 0.001 和 1. 正式上限设为 0.003 和 2.
- **耗时** CUDA Event 只计目标 launch, 排除输入生成、预排、JIT、参考计算和 NCU. 5 次预热含首次校验, 每序 7 组, 每组取 3 次均值. 耗时列为正逆序共 14 个组均值的中位数, 设备自动频率.
- **配对** 每序用各自 7 个组均值的中位数计算 `g = 1 - T候选 / T基线`. 两序等权平均得到 G, 耗时占比为 `1 - G`, 加速比为 `1 / (1 - G)`. 各输入和计时范围独立计算. 另跑 A/A 正逆序, 取两版 `abs(T逆 / T正 - 1)` 的较大值为噪声 N.
- **门槛** 两种输入和两种范围分别核对每序节时大于 N, 且 `G >= max(1%, 2*N)`. 按[现行准入规则](../../.agents/skills/kernel-tune/references/mainline.md), 独立复测须重新编译并换输入. 正文数值来自历史配对. 独立复测使用种子 1733.

## 复现

从仓库根目录运行以下命令，只需 CUDA SDK 和支持 sm_90a 的设备。保留 `mainline/*.cu` 与 [benchmark.hpp](benchmark.hpp) 的相对路径。可将 `prmt` 换成 `scalar` 或 `bits`。以下命令只测 `transform_b`，整核数据来自历史 JIT 实验。

```bash
mkdir -p codex-output
work=$(mktemp -d "$PWD/codex-output/mxfp4-XXXXXXXX")
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/mxfp4/mainline/prmt.cu -o "$work/prmt"
"$work/prmt" unit
"$work/prmt" mixed
```

整核使用 [Humming 2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc) 和 [Apache-2.0 许可](LICENSE). 完整复测需要 Humming 的 Python 依赖、CUDA bindings 和支持 sm_90a 的设备. 历史环境为 H20-3e 78 SM, 驱动 580.105.08, PyTorch 2.8.0+cu128, CUDA 12.8.93. JIT 使用 NVRTC compute_90a 和 ptxas sm_90a -O3 --register-usage-level=10, 含行号, 关闭 NVRTC PCH.

历史 NCU 对 `mixed` 的第 6 次匹配启动单独采集，KDA 的 123 项预设中有 118 项有效，缺失项保留 N/A。

## 指标定义

| 指标 | 计算方式 |
|---|---|
| 有效计算吞吐 | `2MNK / (耗时 us * 10^6)` TFLOP/s. 独立版按每秒转换的权重数计 |
| 稠密 FP8 峰值估算 | `sm__ops_path_tensor_src_fp8_sparsity_off.avg.peak_sustained` 为每 SM 每周期 2048 FLOP, 乘 78 SM 和标称 1.98 GHz 得 316.29 TFLOP/s |
| DRAM 带宽 | 同次 NCU 的 `dram__bytes_read.sum.per_second` 加 `dram__bytes_write.sum.per_second`, 除以 10^9. 峰值按 6016 bit 和 3.201 GHz 双倍传输估算为 4814.30 GB/s |
| 峰值出处 | KDA 的 `device__attribute_multiprocessor_count`, `device__attribute_clock_rate`, `device__attribute_global_memory_bus_width` 和 `device__attribute_memory_clock_rate`. 峰值估算与 NCU 实际频率下的管线利用率分列 |
| 执行与等待 | Tensor 和 ALU 活跃相对 elapsed 周期, Occupancy 相对 active 周期. PC 原因占比用对应样本除以 `smsp__pcsamp_sample_count`. 仅可映射到源行的样本另计 |
| 指令与访存 | 静态指令计数来自 cuobjdump, 动态执行量来自 NCU 的 `smsp__inst_executed.sum`. 普通全局请求不含 TMA, 每个扇区 32 B |
