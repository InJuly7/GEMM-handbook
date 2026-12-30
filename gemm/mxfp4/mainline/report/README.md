# MXFP4 → FP8 主线

| 版本与源码 | 本步变化 | mixed 整核耗时 | 配对报告 |
|---|---|---:|---|
| [scalar](../scalar.cu) | 标量浮点解码 | 5388.65 μs | [起点](scalar.md) |
| [bits](../bits.cu) | 直接构造 E4M3 字节 | 4060.49 μs | [对比 scalar](bits.md) |
| [prmt](../prmt.cu) | 两张表配合字节置换 | 2072.37 μs | [对比 bits](prmt.md) |
