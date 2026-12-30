# Kernel Handbook

按算子查找可运行的实现、优化对照和复测方法。

| 算子 | 阅读入口 | 实验内容 |
|---|---|---|
| [GEMM](gemm/README.md) | [FP16](gemm/fp16/README.md) · [W4A8](gemm/w4a8/README.md) · [MXFP4](gemm/mxfp4/README.md) | 稠密计算、融合反量化与解码 |
| [MQA Logits](mqa-logits/README.md) | [独立示例](mqa-logits/demos/native.cpp) · [性能报告](mqa-logits/reports/native.md) | FP8 分页打分 |
| [TopK](topk/README.md) | [76 版拆解](topk/topk-v2/reports/route.md) · [选择优化](topk/topk-v2-select/README.md) · [联合调优](topk/topk-v2-tuning/README.md) | Top2048 选择、修复与回归 |
| [FlashAttention](flash-attention/README.md) | 待补充 | 预留 |
| [MoE](moe/README.md) | 待补充 | 预留 |

## 实验工具

- [kernel-decompose](.agents/skills/kernel-decompose/SKILL.md) 拆解实现，核对单项收益和整体验收。
- [kernel-report](.agents/skills/kernel-report/SKILL.md) 分析性能计数，生成独立报告与优化路线。
- [kernel-tune](.agents/skills/kernel-tune/SKILL.md) 根据硬件计数定位瓶颈，迭代实现，用配对计时验证收益与回退。
- [third-party](third-party/README.md) 记录外部依赖、上游优化补丁和对照测试的组织方式。

`codex-output/` 是本地实验归档，Git 忽略该目录。运行命令和所需硬件见各章。旧版 SM80、SM90 的入口见 [GEMM 历史实验](gemm/README.md#历史实现与配置实验)。

## 复现实验

仓库提供源码、补丁、驱动、分析脚本和报告。原始计时、设备日志、汇编归档与 profiler 导出只在本地保存。报告中标注“本地”的材料需要按章节说明重新采集或恢复同一批次归档，先核对源码与输入哈希，再运行离线分析。
