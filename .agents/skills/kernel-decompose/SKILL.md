---
name: kernel-decompose
description: 从指定 shape, dtype 命中的 GPU kernel 拆出单点 CUDA 实验, 核对原版覆盖, 为 kernel-tune 提供候选技术和消融证据. 独立诊断用 kernel-report.
---

# 工业级 Kernel 拆分

按[共享代码规范](../kernel-tune/references/cuda-style.md)拆分 CUDA 实现与公共驱动, 核对作用域、矩阵坐标和每线程搬运量. GEMM 的 `benchmark.hpp` 由各版直接引用, 目标 kernel 与显式启动留在各自的 `.cu`.

1. 固定 commit, 设备, shape, dtype, 分发和编译产物. 沿实际路径列全策略和源码位置, 对照 `third-party/kernel-opt-handbook/{STRATEGIES.md,curriculum.json}` 与对应实验.
2. 原版还原时, 每个能独立验证的优化点一个可单独运行的 `.cu`, 相对本步基线只改一个变量. 只有拆开会破坏正确性的协议可以合并, 并写出拆开的错误.
3. 按[验收规则](references/acceptance.md)还原原版. 用 [check_step.py](scripts/check_step.py) 核对策略, 源码和逐轮稳定性, 记录可迁移技术和必要依赖.
4. 构建性能主线时, 按 [kernel-tune 主线准入策略](../kernel-tune/references/mainline.md)重新派生和选择. 移除步骤后重建并复测受影响的后继, 核对模板和开关.
5. 逐项核对原版策略, 实验文件, 基线, 产物, 校验, 实验记录和最终集成版. 缺项继续补, 禁止靠合并跳步, 隐藏在基线或只贴原版宣称完成.
