# TopK

[返回算子目录](../README.md) · [上游打分算子 MQA Logits](../mqa-logits/README.md)

TopK 从已有分数中选出索引。这里的完整调用包括选择和需要的修复，不包含上游打分。各章命令在对应子目录中执行。

| 目标 | 入口 | 证据 |
|---|---|---|
| 理解原始实现和优化主线 | [TopK v2](topk-v2/README.md) | [76 份报告](topk-v2/reports/route.md) · [独立验收](topk-v2/acceptance/README.md) |
| 查看选择阶段的独立实验 | [选择端](topk-v2-select/README.md) | [进展与候选](topk-v2-select/STATUS.md) · [复核记录](topk-v2-select/staging/README.md) |
| 同时优化选择与修复 | [联合调优](topk-v2-tuning/README.md) | [关键路径](topk-v2-tuning/bottleneck.md) · [多输入回归](topk-v2-tuning/general-ci0.md) |

不同驱动的模式字母可能对应不同输入。跨章比较前先核对输入生成器、设备和计时范围。海光硬件事件共用 [MQA 的计数器定义](../mqa-logits/tools/diagnostics.py)。

[本地实验材料说明](../README.md#复现实验)
