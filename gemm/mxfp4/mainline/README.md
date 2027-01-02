# MXFP4 / mixed 整核

以下为嵌入 Humming 的历史整核加速比。各版直接引用 [公共驱动](../benchmark.hpp)，[单独编译](../README.md#复现)时只测 `transform_b`。

| Kernel | 上一版 (基线) | 配对加速比 |
|---|---|---:|
| [scalar](scalar.cu) / [报告](report/scalar.md) | 起点 | - |
| [bits](bits.cu) / [报告](report/bits.md) | scalar | 1.328x |
| [prmt](prmt.cu) / [报告](report/prmt.md) | bits | 1.959x |

[路线与两种计时范围](report/README.md) / [章节与复现](../README.md)
