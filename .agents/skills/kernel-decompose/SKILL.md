---
name: kernel-decompose
description: 根据开源仓库中指定 shape, dtype 的实际 GPU Kernel, 按 kernel-opt-handbook 的最小优化知识点拆出独立, 逐版实测加速的实现. 用于工业级 Kernel 拆解和版本复现. 只要 NCU 诊断时用 kernel-report.
---

# 工业级 Kernel 拆分

1. 固定仓库, commit, 入口, shape, dtype 与硬件. 沿 dispatch 追到实际特化, 记录输入布局, 精度及输出语义. 缺决定性参数且源码无法确定时再询问.
2. 必读项目 `third-party/kernel-opt-handbook/{STRATEGIES.md,curriculum.json}` 相关条目和对应实验. 从目标实现逆向剥离, 再从正确基线正向构建. 每一步只引入一个可独立验证的优化点, 标注真实策略 ID, 源码位置, 父版本和收益假设.
3. 每版一个自包含源文件, 单独构建, 校验, 计时. 按[拆分与验收](references/acceptance.md)控制变量, 复测并运行 [check_step.py](scripts/check_step.py). 只将正确且稳定快于父版的步骤列入递进主线.
4. 交付版本文件和一张演进表. 列出策略, 直接父版, 每组输入的耗时与相邻加速比, 验证状态和原版差距. 保留未通过的尝试, 说明离原实现还缺什么. 没有实机证据就标待测.
