# GEMM

[返回算子目录](../README.md) · [FP16](fp16/README.md) · [W4A8](w4a8/README.md) · [MXFP4](mxfp4/README.md)

两条主实验线在 H20-3e 上运行，固定 M × N × K = 4096 × 8192 × 8192。以下命令均从仓库根目录执行。

## W4A8 融合反量化 GEMM

[从 warp MMA 起步](w4a8/steps/s00_mma.cu)，逐步恢复到 [Humming 原版配置](w4a8/steps/s20_lop.cu)，完整 GEMM 从 10.495 ms 降到 2.071 ms。[反向验证与策略覆盖](w4a8/coverage.md) 单列。旧版 [MXFP4 解码与 JIT 实验](mxfp4/README.md) 单独保留，计时不混用。

## FP16 稠密 GEMM

[LeetCUDA](fp16/leet/README.md) 从 33 个还原版本精简到 **16 个主线文件**，双槽流水和 A 首片预取实测 6.0139 ms。[Humming](fp16/humming/README.md) 从 MMA 到 Stream-K 共 **9 个主线文件**。两条主线均按 ±0.5% 筛选，节时不超过 +0.5% 时需有协同或依赖证据。[原版还原和对照](fp16/README.md) 单独存放。

```bash
PROFILE=0 bash gemm/fp16/tools/run.sh leet gemm/fp16/leet/mainline/p06_mma.cu
```

### 历史实现与配置实验

下表保留原来的 [18 份报告](fp16/legacy/docs/reports.md)。部分旧版本合并了多个变化，单项收益以新版配对实验为准。

| 阅读顺序 | 源码 | 文档 |
|---|---|---|
| 1. LeetCUDA，从合并读取到 MMA 和异步流水 | [SM80](fp16/legacy/SM80/) | [五个优化点](fp16/legacy/docs/SM80/leetcuda.md) · [逐步拆解](fp16/legacy/docs/SM80/README.md) · [实测](fp16/legacy/docs/SM80/results.md) |
| 2. Humming，从 MMA 到 WGMMA 和 Stream-K | [SM90 独立实现](fp16/legacy/SM90/standalone/) | [独立 CUDA 主线与对照](fp16/legacy/docs/SM90/standalone.md) |
| 3. 对照 Humming 框架的实际配置 | [SM90](fp16/legacy/SM90/) | [配置实验](fp16/legacy/docs/SM90/README.md) · [KDA 分析](fp16/legacy/docs/SM90/shape.md) |

### 运行旧版 FP16 实验

在项目根目录执行。第一条列出实现，第二条使用 CUDA Toolkit 和 cuBLAS 编译并测试单个 kernel。

```bash
bash gemm/fp16/legacy/tools/SM80/series.sh list
bash gemm/fp16/legacy/tools/SM80/test.sh test cp_async
```

[tools](fp16/legacy/tools/) 按架构收纳构建、计时、采集和校验脚本。运行 `gemm/fp16/legacy/SM90/standalone/` 中的单个文件只需 CUDA 12.8、cuBLAS 和支持该配置的 Hopper GPU。

## 复用历史数据

保留测量时的源码和哈希。若文件头的编译示例仍写旧目录，把 `FP16/`、`W4A8/`、`MXFP4/` 分别换成 `gemm/fp16/`、`gemm/w4a8/`、`gemm/mxfp4/`。历史 SM80、SM90 的源码、工具和文档集中在 [fp16/legacy/](fp16/legacy/)，临时复现目录中的相对布局不变。各章脚本已使用新路径。
