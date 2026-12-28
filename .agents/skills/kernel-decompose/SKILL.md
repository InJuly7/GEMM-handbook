---
name: kernel-decompose
description: 从指定 shape、dtype 命中的 GPU kernel 拆出单点 CUDA 实验，按 ±0.5% 收益和协同证据剪裁性能主线，核对原版覆盖。独立诊断用 kernel-report。
---

# 工业级 Kernel 拆分

1. 固定 commit、设备、shape、dtype、分发和编译产物。沿实际路径列全策略和源码位置，对照 `third-party/kernel-opt-handbook/{STRATEGIES.md,curriculum.json}` 与对应实验。
2. 每个能独立验证的优化点一个可单独运行的 `.cu`。相对直接父版只改一个变量。只有拆开会破坏正确性的协议可以合并，并写出拆开的错误。
3. 按[验收规则](references/acceptance.md)复测。目标输入正逆两轮平均节时在 ±0.5% 内（含边界）的步骤和回退默认移入实验。只有反向消融证明协同或存在必要依赖才保留。用 [check_step.py](scripts/check_step.py) 分别检查收益区间与稳定性。
4. 主线只从上一个保留版递增。移除后重建并复测所有后继，禁止通过模板、开关或复制把被移除的优化带回主线。保留实验源码和报告。
5. 逐项核对原版策略、实验文件、父版、产物、校验、报告和最终集成版。缺项继续补，禁止靠合并跳步、隐藏在基线或只贴原版宣称完成。
