# GEMM Handbook

FP16 稠密矩阵乘法，固定 M × N × K = 4096 × 8192 × 8192。实测设备为 H20-3e。

**[18 份主线 kernel 测试报告](docs/reports.md)**　从本版 NCU 指标选下一步优化策略，再看主线和对照实验是否验证了预期。

| 阅读顺序 | 源码 | 文档 |
|---|---|---|
| 1. LeetCUDA，从合并读取到 MMA 和异步流水 | [SM80](SM80/) | [五个优化点](docs/SM80/leetcuda.md) · [逐步拆解](docs/SM80/README.md) · [实测](docs/SM80/results.md) |
| 2. Humming，从 MMA 到 WGMMA 和 Stream-K | [SM90/standalone](SM90/standalone/) | [独立 CUDA 主线与对照](docs/SM90/standalone.md) |
| 3. 对照 Humming 框架的实际配置 | [SM90](SM90/) | [配置实验](docs/SM90/README.md) · [KDA 分析](docs/SM90/shape.md) |

## 运行

在项目根目录执行。第一条列出实现，第二条使用 CUDA Toolkit 和 cuBLAS 编译并测试单个 kernel。

```bash
bash tools/SM80/series.sh list
bash tools/SM80/test.sh test cp_async
```

[tools](tools/) 按架构收纳构建、计时、采集和校验脚本。运行 `SM90/standalone/` 中的单个文件只需 CUDA 12.8、cuBLAS 和支持该配置的 Hopper GPU。

## 可选依赖

- 复现 Humming 框架实验时，在项目根目录执行 `git submodule update --init third-party/humming`，取回固定版本的源码。
- 分析 NCU 报告需要 [KDA](https://github.com/NVlabs/kda)，校验优化策略需要 [kernel-opt-handbook](https://github.com/InJuly7/kernel-opt-handbook)。[third-party](third-party/) 中的两个相对链接分别指向项目根目录外的 `../kda` 和 `../kernel-opt-handbook`。

文档中的 `codex-output/` 链接指向本地实验记录。Git 忽略该目录，复测方法见各章。
