# Humming FP16 性能主线

**从 [m00](mainline/m00_base.cu) 依次读到 [m08](mainline/m08_stream.cu)，共 9 个文件。** 在 H20-3e 上，4096 × 8192 × 8192 的随机输入耗时从 6.0928 降至 3.9684 ms，累计节时 34.87%。FP16 输入、累加和输出，只计 GEMM，权重预排在计时外。

| 目录 | 用途 |
|---|---|
| [mainline](mainline/) | 9 个顺序版本，每版只继承上一版。[配对计时与 NCU 数据](../reports/humming.md) |
| [controls](controls/) | 9 个单项消融，验证保留或移除某一项的影响。每个对照的直接父版见[消融表](../reports/humming.md#独立消融实验)。 |
| [experiments](experiments/) | 原来的 24 个还原版本、6 个方形分支和 5 个消融。保留[原版配置和旧测量](../reports/experiments.md)，与新主线隔离。 |

## 每步的取舍

正序和逆序分别计算 1 − 子版中位数 / 父版中位数，用两轮随机输入的未舍入均值判断是否落入闭区间 [−0.5%, +0.5%]。区间内只保留可验证的协同或前置依赖。加速判定另用[两组输入和 A/A 噪声](../README.md#复测)。

| 新主线 | 原实验对应项 | 唯一变化 | 平均节时 | 留在主线的依据 |
|---|---|---|---:|---|
| [m00](../reports/m00_base.md) | g00 | MMA、N×K 权重、两级流水 | — | 统一基线 |
| [m01](../reports/m01_flat.md) | g01 | B 按 K/8×N×8 排列并匹配取址 | +0.849% | 终点改回连续 N×K 后慢约 14.89% |
| [m02](../reports/m02_ring.md) | g03 | 两级改为三级 | −0.031% | m07 需要三级 |
| [m03](../reports/m03_unroll.md) | g04 | 展开消费端三级循环 | +1.744% | 关掉展开后终点慢约 1.43% |
| [m04](../reports/m04_persistent.md) | h01 | 2048 个 CTA 改为常驻 156 个 | −0.439% | m07 关闭常驻调度后慢约 3.04% |
| [m05](../reports/m05_cta.md) | h02 | CTA 从 128×128 改为 64×256 | −2.588% | 给后续 warp N64 的 WGMMA 提供四个 N 方向 warp，单步有回退 |
| [m06](../reports/m06_warp.md) | h03 | warp N32 改为 N64，匹配线程数 | +1.673% | 当前 MMA 步骤有收益 |
| [m07](../reports/m07_ss.md) | h03a | MMA 改为 WGMMA SS，保持线性列序 | +32.479% | HGMMA 峰值比达到 95.01% |
| [m08](../reports/m08_stream.md) | h11a | 尾波沿 K 分工，首段发布，其余 half2 原子加 | +2.274% | SM 活跃极差从 4.50% 降到 0.67% |

旧编号只用于追溯策略。新主线全部重新编译、校验、计时和采样。上游配置还原在 [h12](../reports/h12_stream.md) 结束，性能主线在 m08 结束。两者的批次和数据搬运路径不同。

## 协同与依赖验证

- **三级流水**　把 m07 的阶段数单独降到 2，nvcc 命中 [context.cuh 第 99 行](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/utils/context.cuh#L99-L100) 的静态断言。这是该 Humming 特化的限制。保持 warp N64 只改回 128×128 也会命中下一行断言，此时 N 方向仅有两个 warp。两个负向编译日志分别在本地 `codex-output/clean16/dependency/{only_stages,square}.cu.log`。
- **常驻调度**　[m04](../reports/m04_persistent.md) 在 MMA 下慢 0.439%。到 WGMMA 后，[c01](../reports/c01_no_grid.md) 只改网格，随机两轮分别慢 2.885% 和 3.193%，都超过 0.399% 的 A/A 噪声。整数两轮也都慢约 3%。因此保留 m04。
- **分块依赖的边界**　[c02](../reports/c02_no_wide.md) 把 warp N 改回 32 后，[c03](../reports/c03_square.md) 可以正常跑方形 CTA。两项单独变化都未稳定提速。保留 m05 是为了满足目标分块组合，不代表 64×256 优于所有方形配置。

## 从后续版本移除的实现

| 旧版 | 去向与检查 |
|---|---|
| g02、h00 | 不复用输出区，B 从固定基址按坐标读取。终点单独加回[共享复用](../reports/c04_reuse.md)和[滚动指针](../reports/c07_advance.md)，平均节时分别为 0.274% 和 0.049%。 |
| h04、h11 | 线性 B 列序、M 分组为 1。终点加回[列置换](../reports/c08_permute.md)和[M 分组 36](../reports/c09_raster.md)，平均节时分别为 0.266% 和 0.249%。 |
| h04a、h05、h05a、h06、h07、h07a、h08 | 整组留作实验。mbarrier 和 TMA A 原来有回退，其余小收益项也没有保留这条路径的必要。主线沿用 cp.async 和普通写回，没有 TMA 描述符构造、数据预取或 TMA 写回调用。 |
| h09、h09a、h10、h12 | 不使用专职生产者、生产端展开、动态寄存器预算和 TMA 归约。m08 只在 m07 上新增 Stream-K 分工及必要的归约协议。 |

Humming 模板需要部分值为 false 或 0 的接口常量。主线不包含上述实验实现和调用。[验收脚本](../tools/lineage.py) 检查父版连续性、额外源码差异、必要配置、SASS 和协同证据。实验文件不会被主线 include。

## 复测

在项目根目录执行，先按[环境说明](../README.md#复测)准备 Humming 头文件。只执行主线的正确性和计时可用第一条命令。

```bash
MAIN_ONLY=1 PROFILE=0 OUT=codex-output/main-only bash gemm/fp16/tools/run.sh humming
```

完整验收还需 9 个消融版本，尤其是 c01。使用新目录采集后生成独立报告。

```bash
export OUT="codex-output/humming-$(date +%s)"
bash gemm/fp16/tools/run.sh humming
bash gemm/fp16/tools/analyze.sh humming
python3 gemm/fp16/tools/report.py --track humming --out "$OUT"
```
