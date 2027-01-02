# Kernel Handbook

按算子选择主线。每章按优化顺序列出源码、计时与逐版分析。

| 算子 | 主线 | 报告 |
|---|---|---|
| FP16 稠密 GEMM | [16 版源码](gemm/fp16/mainline/README.md) | [从线程分块到 Stream-K](gemm/fp16/mainline/report/README.md) |
| W4A8 融合反量化 GEMM | [8 版源码](gemm/w4a8/mainline/README.md) | [从 warp MMA 到生产与计算分工](gemm/w4a8/mainline/report/README.md) |
| MXFP4 → FP8 | [3 版解码源码](gemm/mxfp4/mainline/README.md) | [从逐值转换到字节置换](gemm/mxfp4/mainline/report/README.md) |
| FlashAttention | [源码](flash-attention/mainline/) | [学习路线](flash-attention/mainline/report/README.md) |
| MQA Logits | [源码](mqa-logits/mainline/) | [从标量到整页写回](mqa-logits/mainline/report/README.md) |
| TopK | [源码](topk/mainline/) | [从逐位二分到合并行头读取](topk/mainline/report/README.md) |

## GEMM 复测

FP16 和 W4A8 在 H20-3e 上使用 M × N × K = 4096 × 8192 × 8192。两个章节的输入精度和计算路径不同，加速比只在各自的主线内比较。

- [FP16 编译与校验](gemm/fp16/README.md#复测)。终点 `stream_64` 在均匀随机输入下耗时 3.8902 ms，吞吐为 141.32 TFLOP/s。
- [W4A8 编译与校验](gemm/w4a8/README.md#编译与运行)。mixed 输入下，耗时从 12.2758 ms 降到 2.0773 ms，首尾配对加速 5.910×。
- [MXFP4 独立解码编译与校验](gemm/mxfp4/README.md#复现)。`transform_b` 单独测试解码，报告另列嵌入 Humming 后的历史整核数据。
