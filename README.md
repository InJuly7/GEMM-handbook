# GEMM Handbook

两条实验线都在 H20-3e 上运行，固定 M × N × K = 4096 × 8192 × 8192。

| 实验线 | 从这里开始 |
|---|---|
| Humming W4A8 融合反量化 GEMM | [28 版整核还原与性能主线](W4A8/README.md) · [逐版报告](W4A8/reports/route.md) |
| FP16 稠密 GEMM | [章节](gemm/fp16/README.md) · [18 版主线和加速比](gemm/fp16/mainline/README.md) · [逐版报告](gemm/fp16/mainline/report/README.md) |

## W4A8 融合反量化 GEMM

[从 warp MMA 起步](W4A8/steps/s00_mma.cu)，逐步恢复到 [Humming 原版配置](W4A8/steps/s20_lop.cu)，完整 GEMM 从 10.495 ms 降到 2.071 ms。[反向验证与策略覆盖](W4A8/coverage.md) 单列。

## FP16 稠密 GEMM

[18 版主线](gemm/fp16/mainline/README.md)从 [thread_tile_4x8](gemm/fp16/mainline/thread_tile_4x8.cu) 一路读到 Stream-K。形状固定为 4096 × 8192 × 8192，加速比只和上一版配对。17 步中有 16 步通过性能准入。[next_a → mma_prepacked](gemm/fp16/mainline/report/mma_prepacked.md) 切换实现和 B 布局，H20 同卡实测 **0.850x**，耗时增加 17.59%，换输入复测增加 17.61%。这一步保留在阅读顺序中，计时不含 B 预排。

[54 份单文件实现](gemm/fp16/experiments/report/standalone/README.md)可按策略名定位，编译只需 CUDA Toolkit 和标准库。

在 H20 上运行 [Stream-K](gemm/fp16/mainline/stream_k.cu) 的示例

```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/fp16/mainline/stream_k.cu -lcublas -o bench
./bench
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

- 复现历史 Humming 框架实验时，在项目根目录执行 `git submodule update --init third-party/humming`，取回固定版本的源码。
- 分析 NCU 报告需要 [KDA](https://github.com/NVlabs/kda)，校验优化策略需要 [kernel-opt-handbook](https://github.com/InJuly7/kernel-opt-handbook)。[third-party](third-party/) 中的两个相对链接分别指向项目根目录外的 `../kda` 和 `../kernel-opt-handbook`。

文档中的 `codex-output/` 链接指向本地实验记录。Git 忽略该目录，复测方法见各章。
