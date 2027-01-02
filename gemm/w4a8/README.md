# W4A8 融合反量化 GEMM

[返回手册](../../README.md) / [主线源码](mainline/README.md) / [优化路线](mainline/report/README.md)

在 H20-3e 上，8 版主线将 mixed 整核耗时从 **12.2758 ms 降至 2.0773 ms**，首尾配对加速 **5.910×**。每个 `.cu` 包含完整的 CUDA/PTX 实现和启动入口，只引入[公共驱动](benchmark.hpp)。编译和运行无需 Humming 源码。

| 从哪里读 | 重点 |
|---|---|
| [mma](mainline/report/mma.md) -> [rs](mainline/report/rs.md) | 保持两级流水, 比较 warp MMA 和原生 FP8 WGMMA RS |
| [rs_async](mainline/report/rs_async.md) -> [async_copy](mainline/report/async_copy.md) | 先改异步拷贝, 再引入三级预取 |
| [bits](mainline/report/bits.md) -> [table](mainline/report/table.md) -> [prmt](mainline/report/prmt.md) | 从直接构造位域走到四路字节置换 |
| [ws](mainline/report/ws.md) | 生产和计算分工. 额外常驻和展开未稳定通过复测 |

## 输入与正确性

固定 M × N × K = 4096 × 8192 × 8192。A 为 E4M3，行尺度为 1。B[N,K] 为 E2M1，沿 K 每 32 个元素共用一个 E8M0 指数。结果用 FP32 累加，写回 FP16。结论限于当前整块形状和指数范围。

- `mixed` 覆盖 16 种半字节编码，指数 b 为 116 到 127。负零在[预排](benchmark.hpp#L94)前归零。解码使用 e = b − min(b) + 1，先将幅值乘以 2^(e−6)，尾处理补乘 2^6 和 2^(min(b)−128)。
- `unit` 仅使用 ±1，b = 127，要求零误差。驱动在计时前后逐一校验全部 33,554,432 个输出。与 cuBLAS FP32 参考相比，mixed 最大绝对误差须不超过 2，相对 L2 误差须不超过 0.003。MMA 和 WGMMA 的舍入路径不同，逐位比较使用同一路径的基准输出。

## 编译与运行

在仓库根目录使用 CUDA 12.8.93 和支持 SM90a 的 GPU。单独复制时，保留 `mainline/` 与 `benchmark.hpp` 的相对位置。

```bash
mkdir -p codex-output
out=$(mktemp -d "$PWD/codex-output/w4a8-XXXXXXXX")
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/w4a8/mainline/ws.cu -lcublas -lcuda -o "$out/ws"
"$out/ws" unit
"$out/ws" mixed
```

把 `ws.cu` 换成[源码索引](mainline/README.md)中的其他文件即可复测对应版本。默认种子为 1729，编译时加 `-DW4A8_SEED=1733` 可切换复测输入。

## 计时与复测

CUDA Event 只计融合解码、矩阵计算和写回。输入生成、预排和正确性检查在计时之外。每次预热 5 次，再记录 7 个批均值，每批 3 次。表中耗时取正序和逆序共 14 个批均值的中位数。

同卡先按正序、再按逆序运行基线和候选。各序用批均值的中位数计算节时，取两序节时的平均值 G，加速比为 1/(1−G)。另跑 A/A 正逆序，以两版自身中位数比值偏离 1 的较大值为噪声 N。mixed 两序节时都须超过 N，且 G 至少为 max(1%, 2N)。unit 任一序的回退不得超过其噪声。获胜版换种子重新编译复测。

吞吐峰值按 78 个 SM 和 1.98 GHz 标称时钟估算。FP16 HMMA 路径为 105.43 TFLOP/s，FP8 QGMMA 路径为 316.29 TFLOP/s。显存峰值按 6016 位总线和 3.201 GHz 双倍传输估算为 4814.30 GB/s。NCU 计数单独采集。

报告保留未入选方向的实测对比。源码链接指向入选版本。策略来源为 [Humming 2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc)，见[许可证](LICENSE)。
