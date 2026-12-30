# Humming W4A8 · 从 warp MMA 到原版 WGMMA

**按顺序读 [28 版整核还原表](reports/route.md)。** 每行都能打开独立 CUDA 文件、直接父版和测量报告。H20-3e 上，M4096 × N8192 × K8192 的 mixed 耗时从 **10.4947 ms 降到 2.0706 ms，约 5.07×**。原版参照 2.0718 ms，两版目标函数的机器码相同。

| 想看什么 | 入口 | 如何解读 |
|---|---|---|
| 原版用了哪些优化 | [28 版还原](steps/) · [策略索引](coverage.md) | 从同步搬运、标量解码、warp MMA 开始，保留零收益和回退 |
| 只看经筛选的优化过程 | [10 版性能主线](reports/route.md#重新派生的性能主线) | 共同起点加 p01–p09。先改计算路径，再加解码、独立生产组和展开 |
| 取消某个优化会怎样 | [42 个反向实验](reports/route.md#反向实验) | 主要从 s20 分叉，负数表示关闭后变慢，另有 10 个 [顺序实验](reports/route.md#优化顺序与未入选后继) |
| 只对比解码 | [原来的 4 步与 3 个对照](mainline/README.md) | 保留历史目录名和构建指纹。固定最终调度，单独统计 |

整核部分有 28 个还原文件、19 个重排候选和 [1 个上游参照](reference/original.cu)，另有 42 个反向实验。加上历史解码专项的 7 个文件，合计 97 个独立程序。性能主线引用已验证的源文件，不重复复制。

## 哪些变化最重要

- **换指令路径**　[s05 → s06](reports/route/s06_wgmma.md) 节时 66.87%。warp MMA 的目标代码先解包到 FP16 再做 HMMA，WGMMA 直接使用 E4M3 QGMMA。两条路径对 mixed 的舍入不同。
- **看引入顺序**　直接构造 E4M3 字节在 [s01](reports/route/s01_bits.md) 回退 2.30%，移到 WGMMA 和异步搬运后，[p04](reports/route/p04_bits.md) 节时 12.16%。单步收益不能相加。
- **区分最快候选和原版**　[s15](reports/route/s15_unroll.md) 的 CTA M64 实测 2.0381 ms，改回原版 M88 后耗时升到 2.073 ms。两者的有效输出形状相同。[尾波分析](coverage.md#两个容易误读的结果)解释了这个差异的可能来源。

## 性能主线如何筛选

以 mixed 为目标。每轮单独算 1 − 子版中位数 / 直接父版中位数，取正逆两轮带符号平均。严格超过 +0.5% 且 unit、mixed 各两轮都超过 A/A 噪声才直接保留。A/A 噪声取父、子各自独立重复的中位数之比偏离 1 的较大值。每个程序报告的独立耗时为两轮 14 个批均值的中位数。

性能主线终点 [p09](performance/p09_unroll.cu) 为 2.0570 ms。有两步例外。[p01](reports/route/p01_depth.md) 的三级流水满足上游 WGMMA 的静态断言。[p07](reports/route/p07_ws.md#固定后继的反向复测) 的独立生产组在固定常驻调度和展开后做反向复测，关掉它使 mixed 两轮分别变慢 9.13% 和 9.20%。两步自身的回退均按原值展示。p10 及后续候选另列，不引入性能主线。

## 上游终点与输入

固定 [Humming 2c3631b](https://github.com/vllm-project/humming/tree/2c3631b780f7ae76fccf8f615a392963a483c0dc) 的 dense 路径。保留实际 JIT 特化的布局、调度与算术类型。CTA 88×256×128，warp 88×32×128，四级流水，TMA、warp specialization、WGMMA RS，关闭 Stream-K。78 个 CTA，每个 384 线程、161792 B 动态共享内存。程序面向此固定形状及 H20-3e，不能直接代替通用分发器。

1. 输入 A 为 E4M3，每 token 尺度取 1。逻辑 B[N,K] 为 E2M1，每 32 个 K 元素共用 E8M0 指数 b。计时前归一化负零并用 [weight_repack_nk](../../third-party/humming/humming/include/humming/kernel/process.cuh#L130) 模式 2 预排权重。指数跨度不超过 11，不覆盖更宽跨度的重新量化。
2. [transform_b](../../third-party/humming/humming/include/humming/mma/wgmma.cuh#L86) 在主循环中调用 [融合解码](../../third-party/humming/humming/include/humming/datatype/dequant_fused.cuh#L57)。每次消费四个打包权重字和一个尺度字。内部 e = b − min(b) + 1，范围 1 到 12。每个幅值乘 2^(e−6)，输出阶段再乘 2^6 和 2^(min(b)−128)，得到原尺度 2^(b−127)。
3. 每四个寄存器交换中间两个以匹配 RS 布局，寄存器片段直接送给 `wgmma.mma_async.sync.aligned.m64n88k32.f32.e4m3.e4m3`，FP32 累加后写回 FP16。主循环没有额外的全局反量化输出。驱动为独立参考而分配的浮点 B 只供 cuBLAS 使用。

## 正确性与计时

每份 CUDA 自带输入生成、预排、cuBLAS FP32 严格模式参考、全量校验、预热和计时。unit 的 A、B 为 ±1，指数 b=127。mixed 使用固定整数散列，B 覆盖 16 种 E2M1 编码，b 在 116 到 127。输入的 token 尺度为 1，仅覆盖这一组预设分布。

每批测试前后分别检查 33,554,432 个输出。unit 要求零误差，mixed 的相对 L2 ≤ 0.003、最大绝对误差 ≤ 2。另按实际算术路径逐位校验，warp MMA 以 s00 为金样，WGMMA 以 original 为金样。两份 unit 金样逐位相同。日志中的 `upstream=exact` 表示与传入的金样一致。

| mixed 路径 | 对 FP32 最大绝对误差 | 相对 L2 |
|---|---:|---:|
| warp MMA | 0.121826 | 0.00020705 |
| WGMMA RS | 1.432907 | 0.00187783 |

CUDA Event 只包住完整 GEMM，预热 5 次，7 批各 3 次。排除权重预排、独立参考和 profiler。常规计时使用自动频率。正序、逆序、A/A 正序和 A/A 逆序各用新进程。本次按还原、重排、反向修订分批采集，跨批共用相同配置的父版日志，接近噪声的差异需谨慎解读。协同判定另用同批开关对照。

## 复现整核实验

在仓库根目录运行。CUDA 12.8.93、驱动 580.105.08、NCU 2025.1.1，依赖 Humming 头文件、CUDA Driver API 和 cuBLAS。单版无需 JIT 或 Python。

```bash
git submodule update --init third-party/humming
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90a --expt-relaxed-constexpr \
  -Ithird-party/humming/humming/include gemm/w4a8/steps/s20_lop.cu -lcublas -lcuda -o /tmp/w4a8
/tmp/w4a8 mixed
```

全量复测需 NCU 性能计数器权限、[KDA 与策略库](../../third-party/README.md)及 NCU 的 extras/python。脚本保留原始日志，使用新目录，报告在全部核验后重新生成。

```bash
export OUT="codex-output/w4steps-$(date +%s)"
bash gemm/w4a8/tools/route.sh
bash gemm/w4a8/tools/route_analyze.sh
```

NCU 只采 mixed 的第 6 次 humming，full、kernel replay、base 时钟、清缓存。KDA 每版有效 118/123，其余 5 项为 UTCHMMA、tensor memory、UTCMMA、ICC 和 GCC 请求相关计数器，缺失项不补零。PC 采样位置仅用于诊断。

[核验与报告脚本](tools/route.py)校对 JIT 指纹、源文件、头文件、launch、SASS、NCU、数值及配对。原始记录保存在本地 `codex-output/w4steps/`。上游许可见 [Apache 2.0](LICENSE)。
