# GEMM Handbook

两条实验线都在 H20-3e 上运行，固定 M × N × K = 4096 × 8192 × 8192。

| 实验线 | 从这里开始 |
|---|---|
| Humming W4A8 融合反量化 GEMM | [28 版整核还原与性能主线](W4A8/README.md) · [逐版报告](W4A8/reports/route.md) |
| FP16 稠密 GEMM | [测试结论](FP16/README.md) · [LeetCUDA 16 版主线](FP16/reports/leet.md) · [Humming 9 版主线](FP16/reports/humming.md) |

## W4A8 融合反量化 GEMM

[从 warp MMA 起步](W4A8/steps/s00_mma.cu)，逐步恢复到 [Humming 原版配置](W4A8/steps/s20_lop.cu)，完整 GEMM 从 10.495 ms 降到 2.071 ms。[反向验证与策略覆盖](W4A8/coverage.md) 单列。

## FP16 稠密 GEMM

[LeetCUDA](FP16/leet/README.md) 从 33 个还原版本精简到 **16 个主线文件**，双槽流水和 A 首片预取实测 6.0139 ms。[Humming](FP16/humming/README.md) 从 MMA 到 Stream-K 共 **9 个主线文件**。两条主线均按 ±0.5% 筛选，区间内保留项需有协同或依赖证据。[原版还原和对照](FP16/README.md) 单独存放。

```bash
PROFILE=0 bash FP16/tools/run.sh leet FP16/leet/mainline/p06_mma.cu
```

### 历史实现与配置实验

下表保留原来的 [18 份报告](docs/reports.md)。部分旧版本合并了多个变化，单项收益以新版配对实验为准。

| 阅读顺序 | 源码 | 文档 |
|---|---|---|
| 1. LeetCUDA，从合并读取到 MMA 和异步流水 | [SM80](SM80/) | [五个优化点](docs/SM80/leetcuda.md) · [逐步拆解](docs/SM80/README.md) · [实测](docs/SM80/results.md) |
| 2. Humming，从 MMA 到 WGMMA 和 Stream-K | [SM90/standalone](SM90/standalone/) | [独立 CUDA 主线与对照](docs/SM90/standalone.md) |
| 3. 对照 Humming 框架的实际配置 | [SM90](SM90/) | [配置实验](docs/SM90/README.md) · [KDA 分析](docs/SM90/shape.md) |

### 运行旧版 FP16 实验

在项目根目录执行。第一条列出实现，第二条使用 CUDA Toolkit 和 cuBLAS 编译并测试单个 kernel。

```bash
bash tools/SM80/series.sh list
bash tools/SM80/test.sh test cp_async
```

[tools](tools/) 按架构收纳构建、计时、采集和校验脚本。运行 `SM90/standalone/` 中的单个文件只需 CUDA 12.8、cuBLAS 和支持该配置的 Hopper GPU。

## 可选依赖

- 运行新版 FP16 Humming 程序或复现框架实验时，在项目根目录执行 `git submodule update --init third-party/humming`，取回固定版本的源码。
- 分析 NCU 报告需要 [KDA](https://github.com/NVlabs/kda)，校验优化策略需要 [kernel-opt-handbook](https://github.com/InJuly7/kernel-opt-handbook)。[third-party](third-party/) 中的两个相对链接分别指向项目根目录外的 `../kda` 和 `../kernel-opt-handbook`。

文档中的 `codex-output/` 链接指向本地实验记录。Git 忽略该目录，复测方法见各章。
