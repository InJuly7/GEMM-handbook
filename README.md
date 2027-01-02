# GEMM Handbook

两条实验线都在 H20-3e 上运行，固定 M × N × K = 4096 × 8192 × 8192。

| 实验线 | 从这里开始 |
|---|---|
| W4A8 融合反量化 GEMM | [章节](gemm/w4a8/README.md) · [8 版主线](gemm/w4a8/mainline/README.md) · [逐版报告](gemm/w4a8/mainline/report/README.md) |
| FP16 稠密 GEMM | [章节](gemm/fp16/README.md) · [16 版主线和加速比](gemm/fp16/mainline/README.md) · [逐版报告](gemm/fp16/mainline/report/README.md) |

## W4A8 融合反量化 GEMM

[8 版性能主线](gemm/w4a8/mainline/report/README.md)从 [mma](gemm/w4a8/mainline/mma.cu) 的 12.2758 ms 降至 [ws](gemm/w4a8/mainline/ws.cu) 的 2.0773 ms，mixed 首尾配对加速 5.910x。各版只需 CUDA 工具链和[公共驱动](gemm/w4a8/benchmark.hpp)，无需 Humming 源码。选型方法见[计时与复测](gemm/w4a8/README.md#计时与复测)。

## FP16 稠密 GEMM

[16 版主线](gemm/fp16/mainline/README.md)从 [thread_tile_4x8](gemm/fp16/mainline/thread_tile_4x8.cu) 一路读到 Stream-K。形状固定为 4096 × 8192 × 8192，加速比只和上一版配对。15 步均通过初测和换输入复测。自 [next_a](gemm/fp16/mainline/report/next_a.md) 起，保持 B 行主序，依次采用共享面板与 WGMMA SS、常驻调度、尾波切分与寄存器预算。终点 [stream_64](gemm/fp16/mainline/report/stream_64.md) 实测 3.8902 ms，141.32 TFLOP/s。预排分支已归档，详见[重新筛选与实测](gemm/fp16/experiments/report/reselection/README.md)。

每个 kernel 上方都标注了矩阵形状、数据类型、线程分工和启动示例。输入生成、cuBLAS 参考、正确性校验和计时统一放在 [benchmark.hpp](gemm/fp16/benchmark.hpp)。[54 份 Humming 实验](gemm/fp16/experiments/report/standalone/README.md)还使用 [packed.hpp](gemm/fp16/packed.hpp) 预排 B。

在仓库内可以直接编译。需要单独复制源码时，按[复测说明](gemm/fp16/README.md#复测)导出对应的头文件和源码。

在 H20 上运行 [Stream-K](gemm/fp16/mainline/stream_64.cu) 的示例

```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a gemm/fp16/mainline/stream_64.cu -lcublas -o bench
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
