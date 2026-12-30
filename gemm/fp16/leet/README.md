# LeetCUDA FP16 性能主线

**主线共 16 个 .cu，含起点。** H20-3e 随机输入从 64.1261 降到 **6.0139 ms**，累计节时 90.62%，达到 91.41 TFLOP/s。

| 顺序 | 对应旧实验 | 本步变化 | 随机 ms | 平均节时 |
|---|---|---|---:|---:|
| [p00_thread4](../reports/p00_thread4.md) | [l00_thread4](../reports/l00_thread4.md) | 直接读 A/B，每线程 4×8 | 64.1261 | — |
| [p01_thread8](../reports/p01_thread8.md) | [l01_thread8](../reports/l01_thread8.md) | M 方向每线程 4 行增至 8 行，同一 B 值多复用一倍 | 61.0404 | +4.812% |
| [p02_stage_a](../reports/p02_stage_a.md) | [l03_stage_a](../reports/l03_stage_a.md) | A 以 K32 经共享内存跨 warp 复用 | 24.4892 | +59.878% |
| [p03_stage_b](../reports/p03_stage_b.md) | [l04_stage_b](../reports/l04_stage_b.md) | B 以 K32 经共享内存跨 warp 复用 | 22.3143 | +8.892% |
| [p04_vector_a](../reports/p04_vector_a.md) | [l05_vector_a](../reports/l05_vector_a.md) | A 的协作搬运改用 16 B 向量 | 20.8904 | +6.375% |
| [p05_vector_b](../reports/p05_vector_b.md) | [l06_vector_b](../reports/l06_vector_b.md) | B 的协作搬运改用 16 B 向量 | 19.7406 | +5.503% |
| [p06_mma](../reports/p06_mma.md) | [l07_mma](../reports/l07_mma.md) | m16n8k16 MMA 及其必需的寄存器片段映射 | 8.9909 | +54.455% |
| [p07_ld_a](../reports/p07_ld_a.md) | [l08_ld_a](../reports/l08_ld_a.md) | 仅 A 用 ldmatrix.x4 | 8.4379 | +6.151% |
| [p08_pad_b](../reports/p08_pad_b.md) | [l10_pad_b](../reports/l10_pad_b.md) | B 行宽从 128 增至 136 | 6.8402 | +18.939% |
| [p09_ld_b](../reports/p09_ld_b.md) | [l09_ld_b](../reports/l09_ld_b.md) | 仅 B 改用 ldmatrix.x2.trans | 7.1596 | -4.663% |
| [p10_xor_a](../reports/p10_xor_a.md) | [l11_xor_a](../reports/l11_xor_a.md) | A 按 4 行分组异或列地址，读写使用同一映射 | 6.9635 | +2.728% |
| [p11_async_b](../reports/p11_async_b.md) | [l13_async_b](../reports/l13_async_b.md) | B 先用 cp.async.ca，每 K32 提交并等待一组 | 6.7707 | +2.784% |
| [p12_async_a](../reports/p12_async_a.md) | [l12_async_a](../reports/l12_async_a.md) | A 也使用 cp.async.ca，沿用 B 的提交和等待 | 6.3473 | +6.253% |
| [p13_slots](../reports/p13_slots.md) | [l17a_slots](../reports/l17a_slots.md) | 轮转两块共享缓存，仍在提交后立即等待 | 6.5496 | -3.136% |
| [p14_pingpong](../reports/p14_pingpong.md) | [l18_pingpong](../reports/l18_pingpong.md) | 双槽容量不变，提前发下一轮拷贝并在当前计算后等待 | 6.5201 | +0.430% |
| [p15_next_a](../reports/p15_next_a.md) | [l22_next_a](../reports/l22_next_a.md) | 下一轮开始前先取 A 首片段 | 6.0139 | +7.774% |

## 阅读和复测

主线按编号阅读，每个文件包含独立的 kernel、输入生成、cuBLAS 参考、校验和计时。全部程序固定 M × N × K 为 4096 × 8192 × 8192，FP16 输入、累加、输出。只支持这里的整块尺寸。H20-3e 实测数据不代表其他卡或形状。

按每个随机输入的正序、逆序分别算 1 − 子版中位数 / 父版中位数。两轮节时均值落在闭区间 [−0.5%, +0.5%] 时移出主线，只有验证过的依赖或协同才能例外。四组配对都超过 A/A 噪声才标[稳定加速](../README.md#复测)。两种判定独立。

| 位置 | 读法 |
|---|---|
| [性能主线](mainline/) | 从 p00 顺序读。每一步只改一个变量。[配对节时与 NCU 指标](../reports/leet.md) |
| [对照](controls/) | q 版从表里指定的父版分叉。[对照结果](../reports/leet.md#独立消融实验) |
| [还原实验](experiments/) | 旧版 33 个还原步骤含基线，另有提交粒度对照和原始特化。35 个文件保留旧依赖和[旧测量](../reports/leet_experiments.md)。 |

## 哪些变化留在实验里

- **SIMT 合并访问**　原来的 [l02](../reports/l02_lanes.md) 只改变 B 和 C 的列归属。现在 p00 到 p05 都按每 lane 连续 8 列计算。[q01](../reports/q01_lanes.md) 在启用 A/B 共享分块和向量搬运后再重排列，平均节时 −0.162%。p06 起使用 MMA 指令规定的片段布局。协作搬运中的连续 16 B 向量访问仍保留。
- **缓存和提交**　[l13x 至 l17](../reports/leet_experiments.md) 的每 K16 提交、绕过 L1、显式 L2 提示都未带入。每个 K32 提交一次。第一次使用异步搬运时必须提交、等待完成再让 CTA 同步，否则其他线程可能读到未完成的数据。
- **寄存器和写回**　[l19a 至 l21](../reports/l19a_panels.md) 的手动展开和双套寄存器，及 [l24 至 l29](../reports/l24_snake.md) 的蛇形调度、CTA 分条、收集、宽写、寄存器复用、改变搬运顺序都留在实验中。主线在循环内复用一套片段，交替搬 A/B，直接写 32 位。

## 为什么保留两次回退和一次小收益

| 步骤 | 单步节时 | 后续证据 |
|---|---:|---|
| [p09](../reports/p09_ld_b.md) B 转置矩阵加载 | −4.663% | 在双路异步搬运的 p12 上改回手动拼装，[q05](../reports/q05_no_ld_b.md) 慢 9.816%。在终点做相同消融，[q11](../reports/q11_scalar_b.md) 慢 8.558%。 |
| [p13](../reports/p13_slots.md) 第二块共享缓存 | −3.136% | p14 在读当前块期间写下一块。只有一个槽时，两批线程会同时读写同一地址。先单测容量代价，再测重叠。p12 到 p15 总耗时下降约 5.3%。 |
| [p14](../reports/p14_pingpong.md) 搬运与计算重叠 | +0.430% | 唯一的区间内保留项。固定双槽和 A 首片先读，只关闭提前搬运，[q06](../reports/q06_no_overlap.md) 从 6.0139 回到 6.5504 ms，配对慢 8.931%。 |

两个阶段的顺序会改变收益。先对 B 做异步搬运节时 2.784%，之后 A 再节时 6.253%。若先动 A，[q03](../reports/q03_async_a.md) 慢 1.547%。双槽下只预取 A 首片节时 7.774%，只预取 B 的 [q12](../reports/q12_only_b.md) 节时 4.252%。相对 A 版再提前读 B 的 [q09](../reports/q09_next_b.md) 慢 0.154%，且编译产物出现 `LTC128B`。终点只保留 A 首片预取。

[第三槽](../reports/q07_slots3.md) 慢 5.974%。[放宽等待](../reports/q08_wait1.md) 仅相对三槽节时 0.646%，合计仍慢于双槽。两槽时每轮只有一个未完成组，若直接用 `wait_group 1`，下一轮可能读取尚未写好的数据。主线一直等到 `wait_group 0`。终点再加 [CTA 分条](../reports/q10_stripe.md) 只节时 0.039%。

旧版 [l_ref](../reports/l_ref.md) 是上游特化，[l29](../reports/l29_copy_order.md) 是按原顺序还原的终点。它们来自历史批次，仅用于核对路径。新主线 p00–p12 与 q01–q04 同批复测，后半段以相同源码重跑 p12，与 p13–p15、q05–q12 配对。表中展示各版首次正逆两轮的合并中位数，节时用对应批次的父子两轮比值计算。

## 复现

在仓库根目录执行。只看顺序版用第一条。重新生成含消融证据的完整报告需要第二组命令和[采集环境](../README.md#复测)。

```bash
MAIN_ONLY=1 PROFILE=0 OUT=codex-output/leet-quick bash gemm/fp16/tools/run.sh leet

export OUT="codex-output/leet-$(date +%s)"
bash gemm/fp16/tools/run.sh leet
bash gemm/fp16/tools/analyze.sh leet
python3 -B gemm/fp16/tools/report.py --track leet --out "$OUT"
```

[检查脚本](../tools/leet_lineage.py) 逐版比较父子特征、启动和计时代码，核对 HMMA、LDSM、LDGSTS 与动态拷贝数。主线若出现 L1 旁路、LTC128B、shuffle 收集或 128 位写回，检查会失败。上游对应位置见[覆盖清单](../tools/coverage.json)。
