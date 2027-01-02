---
name: kernel-report
description: 用 Nsight Compute 和 KDA 分析 NVIDIA Kernel, 按输入场景写面向代码学习的性能报告, 主线路线表或章节短报. 从本版指标推导下一步优化, 解释已有选型结果. 只诊断, 不改 Kernel.
---

# Kernel 测试报告

解释 CUDA 代码时, 按[共享代码规范](../kernel-tune/references/cuda-style.md)核对作用域、矩阵坐标和每线程搬运量. 核对公共驱动实际启动的 kernel, 分开标明独立测试与嵌入整核的计时范围, 链接当前源码和驱动.

1. **一页一个场景, 一版代码.** 按 [kernel-tune 主线准入策略](../kernel-tune/references/mainline.md)确认场景和基线. 用[主线模板](assets/mainline.md)写单页, [路线表](assets/roadmap.md)串联同一场景各版, [短报](assets/report.md)用于章节摘要.
2. **先讲当前性能.** 开头给耗时, 相对基线的比例和加速比. 对照源码说明输入输出, 执行分工, 吞吐与带宽, 峰值利用率, Roofline 和关键代码变化. 点明收益, 代价和适用条件.
3. **逐项对比.** 每个单项 A-E 和每组协同各写观察, 分析, 策略, 再给独立的三列 NCU 实测表 "指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值". 标出具体版本, 以本版为基线. 组合只用组合实测, 缺测标明原因.
4. **汇总取舍.** 保留耗时, 加速比, 节时和去向汇总, 不可替代逐项指标表. 仅单项均未通过时讨论协同. 缺独立复测证据不能宣称入选. 按[采集与分析口径](references/profiling.md)和 [KDA 分析脚本](scripts/analyze.py)核对数据. 页末默认折叠, 只列本版. 按 KDA `KEY_METRICS` 全量逐行列出 "指标英文(中文) | 数值" (当前 123 项), 保留完整标识和单位, 缺项写 N/A 和原因.
5. 用简洁中文, 标点和符号统一用半角 ASCII. 参照版本统一称为 "基线". 仅使用 KDA 的 profiling 工具分析 NCU 数据. 只解释已有结果, 不执行候选搜索, 调优, 提交或 Kernel 改写.
