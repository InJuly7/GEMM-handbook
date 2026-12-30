# LeetCUDA · FP16 单项实验

**主线只读 p00 → p15_next_a。** 每一版只继承上一行。另见[筛选依据](../leet/README.md)与[旧版还原实验](leet_experiments.md)。

按正逆两轮随机节时的未舍入均值筛选，±0.5% 含边界。稳定加速另看两种输入各两轮是否均超过 A/A 噪声。

## 性能主线

[结论和方法](../README.md) · [指标口径](metrics.md)

点击版本看父子两轮数据、反汇编和下一步。正数表示节时。两组输入各两轮都超过 A/A 噪声才标稳定加速。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 平均节时 | 去向 | 判定 |
|---|---|---|---:|---:|---|---|---|
| [p00_thread4](p00_thread4.md) | — | [直接读 A/B，每线程 4×8](../leet/mainline/p00_thread4.cu#L10) | 64.1261 | — | — | 主线 | 起点 |
| [p01_thread8](p01_thread8.md) | [p00_thread4](p00_thread4.md) | [M 方向每线程 4 行增至 8 行，同一 B 值多复用一倍](../leet/mainline/p01_thread8.cu#L12) | 61.0404 | +4.81% / +4.81% | +4.812% | 主线 | 稳定加速 |
| [p02_stage_a](p02_stage_a.md) | [p01_thread8](p01_thread8.md) | [A 以 K32 经共享内存跨 warp 复用](../leet/mainline/p02_stage_a.cu#L16) | 24.4892 | +59.88% / +59.88% | +59.878% | 主线 | 稳定加速 |
| [p03_stage_b](p03_stage_b.md) | [p02_stage_a](p02_stage_a.md) | [B 以 K32 经共享内存跨 warp 复用](../leet/mainline/p03_stage_b.cu#L18) | 22.3143 | +8.89% / +8.90% | +8.892% | 主线 | 稳定加速 |
| [p04_vector_a](p04_vector_a.md) | [p03_stage_b](p03_stage_b.md) | [A 的协作搬运改用 16 B 向量](../leet/mainline/p04_vector_a.cu#L22) | 20.8904 | +6.39% / +6.36% | +6.375% | 主线 | 稳定加速 |
| [p05_vector_b](p05_vector_b.md) | [p04_vector_a](p04_vector_a.md) | [B 的协作搬运改用 16 B 向量](../leet/mainline/p05_vector_b.cu#L23) | 19.7406 | +5.50% / +5.50% | +5.503% | 主线 | 稳定加速 |
| [p06_mma](p06_mma.md) | [p05_vector_b](p05_vector_b.md) | [m16n8k16 MMA 及其必需的寄存器片段映射](../leet/mainline/p06_mma.cu#L70) | 8.9909 | +54.46% / +54.45% | +54.455% | 主线 | 稳定加速 |
| [p07_ld_a](p07_ld_a.md) | [p06_mma](p06_mma.md) | [仅 A 用 ldmatrix.x4](../leet/mainline/p07_ld_a.cu#L56) | 8.4379 | +6.14% / +6.16% | +6.151% | 主线 | 稳定加速 |
| [p08_pad_b](p08_pad_b.md) | [p07_ld_a](p07_ld_a.md) | [B 行宽从 128 增至 136](../leet/mainline/p08_pad_b.cu#L29) | 6.8402 | +18.89% / +18.99% | +18.939% | 主线 | 稳定加速 |
| [p09_ld_b](p09_ld_b.md) | [p08_pad_b](p08_pad_b.md) | [仅 B 改用 ldmatrix.x2.trans](../leet/mainline/p09_ld_b.cu#L61) | 7.1596 | -4.62% / -4.71% | -4.663% | 异步搬运协同 | 未稳定加速 |
| [p10_xor_a](p10_xor_a.md) | [p09_ld_b](p09_ld_b.md) | [A 按 4 行分组异或列地址，读写使用同一映射](../leet/mainline/p10_xor_a.cu#L34) | 6.9635 | +2.74% / +2.72% | +2.728% | 主线 | 稳定加速 |
| [p11_async_b](p11_async_b.md) | [p10_xor_a](p10_xor_a.md) | [B 先用 cp.async.ca，每 K32 提交并等待一组](../leet/mainline/p11_async_b.cu#L45) | 6.7707 | +2.82% / +2.75% | +2.784% | 主线 | 稳定加速 |
| [p12_async_a](p12_async_a.md) | [p11_async_b](p11_async_b.md) | [A 也使用 cp.async.ca，沿用 B 的提交和等待](../leet/mainline/p12_async_a.cu#L44) | 6.3473 | +6.21% / +6.30% | +6.253% | 主线 | 稳定加速 |
| [p13_slots](p13_slots.md) | [p12_async_a](p12_async_a.md) | [轮转两块共享缓存，仍在提交后立即等待](../leet/mainline/p13_slots.cu#L29) | 6.5496 | -3.03% / -3.24% | -3.136% | 双槽依赖 | 未稳定加速 |
| [p14_pingpong](p14_pingpong.md) | [p13_slots](p13_slots.md) | [双槽容量不变，提前发下一轮拷贝并在当前计算后等待](../leet/mainline/p14_pingpong.cu#L82) | 6.5201 | +0.39% / +0.47% | +0.430% | A 预取协同 | 稳定加速 |
| [p15_next_a](p15_next_a.md) | [p14_pingpong](p14_pingpong.md) | [下一轮开始前先取 A 首片段](../leet/mainline/p15_next_a.cu#L93) | 6.0139 | +7.79% / +7.76% | +7.774% | 主线 | 稳定加速 |

## 独立消融实验

以下对照仅从指定父版分出，不参与后续主线。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 平均节时 | 去向 | 判定 |
|---|---|---|---:|---:|---|---|---|
| [q01_lanes](q01_lanes.md) | [p05_vector_b](p05_vector_b.md) | [共享分块和向量加载后，单独重排 SIMT 的 B/C 列归属](../leet/controls/q01_lanes.cu#L40) | 19.7728 | -0.16% / -0.16% | -0.162% | 对照 | 未稳定加速 |
| [q02_ld_b](q02_ld_b.md) | [p07_ld_a](p07_ld_a.md) | [仅 B 改用 ldmatrix.x2.trans](../leet/controls/q02_ld_b.cu#L61) | 8.8986 | -5.46% / -5.48% | -5.467% | 对照 | 未稳定加速 |
| [q03_async_a](q03_async_a.md) | [p10_xor_a](p10_xor_a.md) | [A 单独使用 cp.async.ca，提交并等待后才能全 CTA 读取](../leet/controls/q03_async_a.cu#L44) | 7.0712 | -1.52% / -1.57% | -1.547% | 对照 | 未稳定加速 |
| [q04_stripe](q04_stripe.md) | [p12_async_a](p12_async_a.md) | [CTA 按 N 方向 2048 列分条](../leet/controls/q04_stripe.cu#L25) | 6.3350 | +0.26% / +0.10% | +0.179% | 对照 | 稳定加速 |
| [q05_no_ld_b](q05_no_ld_b.md) | [p12_async_a](p12_async_a.md) | [双路异步搬运下改回手动拼装 B 片段](../leet/controls/q05_no_ld_b.cu#L67) | 6.9729 | -9.79% / -9.84% | -9.816% | 对照 | 未稳定加速 |
| [q06_no_overlap](q06_no_overlap.md) | [p15_next_a](p15_next_a.md) | [保留双槽与 A 首片先读，关闭下一块提前搬运](../leet/controls/q06_no_overlap.cu#L90) | 6.5504 | -8.99% / -8.87% | -8.931% | 对照 | 未稳定加速 |
| [q07_slots3](q07_slots3.md) | [p15_next_a](p15_next_a.md) | [扩大到三级环形缓冲，保持 wait_group 0](../leet/controls/q07_slots3.cu#L29) | 6.3724 | -6.00% / -5.95% | -5.974% | 对照 | 未稳定加速 |
| [q08_wait1](q08_wait1.md) | [q07_slots3](q07_slots3.md) | [三级缓冲中放宽到 wait_group 1，尾段仍排空](../leet/controls/q08_wait1.cu#L91) | 6.3316 | +0.70% / +0.60% | +0.646% | 对照 | 稳定加速 |
| [q09_next_b](q09_next_b.md) | [p15_next_a](p15_next_a.md) | [下一轮开始前先取 B 首片段](../leet/controls/q09_next_b.cu#L94) | 6.0234 | -0.29% / -0.01% | -0.154% | 对照 | 未稳定加速 |
| [q10_stripe](q10_stripe.md) | [p15_next_a](p15_next_a.md) | [CTA 按 N 方向 2048 列分条](../leet/controls/q10_stripe.cu#L25) | 6.0092 | -0.01% / +0.09% | +0.039% | 对照 | 未稳定加速 |
| [q11_scalar_b](q11_scalar_b.md) | [p15_next_a](p15_next_a.md) | [双槽流水下改回手动拼装 B 片段](../leet/controls/q11_scalar_b.cu#L68) | 6.5277 | -8.63% / -8.49% | -8.558% | 对照 | 未稳定加速 |
| [q12_only_b](q12_only_b.md) | [p14_pingpong](p14_pingpong.md) | [双槽流水中只提前读取 B 首片段](../leet/controls/q12_only_b.cu#L93) | 6.2428 | +4.25% / +4.26% | +4.252% | 对照 | 稳定加速 |
