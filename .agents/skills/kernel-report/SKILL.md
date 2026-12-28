---
name: kernel-report
description: 用 Nsight Compute 和 KDA 诊断 NVIDIA Kernel，生成独立测试报告、逐版优化路线或章节短报。从本版 NCU 指标推导下一版和对照实验的设计，核对实测收益。只诊断，不改 Kernel。
---

# Kernel 测试报告

1. 固定负载、设备、构建和目标 launch。先核对正确性与独立计时，缺失时明确标注。按[采集与判断方法](references/profiling.md)用 KDA 和 [analyze.py](scripts/analyze.py)检查热点与指标覆盖，补采可用缺项，保留原始证据。
2. 默认用[独立报告模板](assets/mainline.md)，每个主线 Kernel 一页。先从本版指标推导改动和验证标准，再回看下一版与对照。多版另用[路线总表模板](assets/roadmap.md)串联各页。仅需章节片段时用[短报告模板](assets/report.md)。
3. 用简洁中文。正文突出关键差距，分组表保留相关指标。未测方向按预计整核收益排序，列 0–6 项，写明依据、置信度与验证方法。证据不足就说明缺什么。
4. 多版报告按[主线筛选口径](references/profiling.md#主线筛选)分列平均节时、稳定性和去向。±0.5% 内含边界，保留项须列协同或依赖证据。缺少剪裁后复测时标待验证。
5. 只使用 KDA 的 profiling 工具。到报告为止，不执行搜索、调优、提交或 Kernel 改写。
