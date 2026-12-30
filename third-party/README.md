# 第三方库与优化方案

[返回算子目录](../README.md)

| 依赖 | 引入方式 | 用途 |
|---|---|---|
| [Humming](https://github.com/vllm-project/humming) | [Git 子模块](../.gitmodules)，固定提交 `2c3631b` | [FP16 配置与独立实现](../gemm/fp16/humming/README.md)、[W4A8 反量化](../gemm/w4a8/README.md) |
| [KDA](https://github.com/NVlabs/kda) | `kda` 相对链接，指向仓库同级的 `../kda` | 性能分析、关键路径归因 |
| [kernel-opt-handbook](https://github.com/InJuly7/kernel-opt-handbook) | `kernel-opt-handbook` 相对链接，指向仓库同级的 `../kernel-opt-handbook` | 优化策略、课程实验和验收 |

在仓库根目录运行 `git submodule update --init third-party/humming` 取回固定版本。两个相对链接需要同级检出对应项目。

## 测试和提交优化代码

在对应算子章节保留独立实现、原版对照、正确性与性能报告。可参考 [TopK 设备端差异](../topk/topk-v2-tuning/patches/cc3-ci0.diff)和[复测方法](../topk/topk-v2-tuning/README.md)。

对接第三方库时记录上游地址、提交、许可证和实际调用入口。在单独工作树应用改动，对比原版与优化版的相同负载，核对性能回退和默认分发。准备上游提交时附上最小补丁、构建命令、测试输入及报告链接。保留原始依赖版本，便于复现。
