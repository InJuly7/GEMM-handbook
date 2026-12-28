---
name: kernel-report
description: 生成可嵌入章节的 NVIDIA Kernel 测试报告. 用于采集 Nsight Compute 指标, 用 KDA kernel-profiling 解读 NCU 报告, 比较版本和按预期收益排序优化方向. 只诊断, 不实现优化.
---

# Kernel 测试报告

1. 固定输入, shape, dtype, 设备, 构建和目标 launch. 可分析单版或父子版. 先确认正确性和独立计时证据, 只有 NCU 时标出缺失项.
2. 按[采集和判断方法](references/profiling.md)使用 `third-party/kda/skills/kernel-profiling` 和 [analyze.py](scripts/analyze.py). 从当前 KDA 读取完整指标清单, 检查各版覆盖率, 补采可用缺项, 保留原始证据.
3. 依据本次优化假设或主瓶颈挑选少量直接指标与代价指标. 结合指令, 热点和反证, 区分观测, 推断及待验证问题.
4. 用[短报告模板](assets/report.md)输出中文 Markdown 片段. 按预计整核耗时降幅从高到低列 **0-6 个**方向, 注明依据, 置信度和验证方法. 证据不足时少列或不列.
5. 到报告为止. 仅使用 KDA 的 profiling 工具, 不运行搜索, 调优, 提交或优化工作流, 不修改 Kernel, 不执行建议的改写.
