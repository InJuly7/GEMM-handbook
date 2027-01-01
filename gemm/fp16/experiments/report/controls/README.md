# FP16 · 独立消融实验

[返回 FP16 主线](../../../mainline/report/README.md)

[结论和方法](../../../README.md) · [指标口径](../../../mainline/report/metrics.md)

正数表示节时. LeetCUDA 沿用历史两组两序判定, Humming 用[独立版主测与保护规则](../standalone/README.md).

| 版本 | 直接基线 | 实验内容 | 随机 ms | 正序 / 逆序节时 | 平均节时 | 去向 | 判定 |
|---|---|---|---:|---:|---|---|---|
| [q01_lanes](q01_lanes.md) | [vector_b](../../../mainline/report/vector_b.md) | [共享分块和向量加载后，单独重排 SIMT 的 B/C 列归属](../../src/controls/q01_lanes.cu#L40) | 19.7728 | -0.16% / -0.16% | -0.162% | 对照 | 未稳定加速 |
| [q02_ld_b](q02_ld_b.md) | [ldmatrix_a](../../../mainline/report/ldmatrix_a.md) | [仅 B 改用 ldmatrix.x2.trans](../../src/controls/q02_ld_b.cu#L61) | 8.8986 | -5.46% / -5.48% | -5.467% | 对照 | 未稳定加速 |
| [q03_async_a](q03_async_a.md) | [11_xor_a](../intermediate/11_xor_a.md) | [A 单独使用 cp.async.ca，提交并等待后才能全 CTA 读取](../../src/controls/q03_async_a.cu#L44) | 7.0712 | -1.52% / -1.57% | -1.547% | 对照 | 未稳定加速 |
| [q04_stripe](q04_stripe.md) | [dual_async](../../../mainline/report/dual_async.md) | [CTA 按 N 方向 2048 列分条](../../src/controls/q04_stripe.cu#L25) | 6.3350 | +0.26% / +0.10% | +0.179% | 对照 | 稳定加速 |
| [q05_no_ld_b](q05_no_ld_b.md) | [dual_async](../../../mainline/report/dual_async.md) | [双路异步搬运下改回手动拼装 B 片段](../../src/controls/q05_no_ld_b.cu#L67) | 6.9729 | -9.79% / -9.84% | -9.816% | 对照 | 未稳定加速 |
| [q06_no_overlap](q06_no_overlap.md) | [next_a](../../../mainline/report/next_a.md) | [保留双槽与 A 首片先读，关闭下一块提前搬运](../../src/controls/q06_no_overlap.cu#L90) | 6.5504 | -8.99% / -8.87% | -8.931% | 对照 | 未稳定加速 |
| [q07_slots3](q07_slots3.md) | [next_a](../../../mainline/report/next_a.md) | [扩大到三级环形缓冲，保持 wait_group 0](../../src/controls/q07_slots3.cu#L29) | 6.3724 | -6.00% / -5.95% | -5.974% | 对照 | 未稳定加速 |
| [q08_wait1](q08_wait1.md) | [q07_slots3](q07_slots3.md) | [三级缓冲中放宽到 wait_group 1，尾段仍排空](../../src/controls/q08_wait1.cu#L91) | 6.3316 | +0.70% / +0.60% | +0.646% | 对照 | 稳定加速 |
| [q09_next_b](q09_next_b.md) | [next_a](../../../mainline/report/next_a.md) | [下一轮开始前先取 B 首片段](../../src/controls/q09_next_b.cu#L94) | 6.0234 | -0.29% / -0.01% | -0.154% | 对照 | 未稳定加速 |
| [q10_stripe](q10_stripe.md) | [next_a](../../../mainline/report/next_a.md) | [CTA 按 N 方向 2048 列分条](../../src/controls/q10_stripe.cu#L25) | 6.0092 | -0.01% / +0.09% | +0.039% | 对照 | 未稳定加速 |
| [q11_scalar_b](q11_scalar_b.md) | [next_a](../../../mainline/report/next_a.md) | [双槽流水下改回手动拼装 B 片段](../../src/controls/q11_scalar_b.cu#L68) | 6.5277 | -8.63% / -8.49% | -8.558% | 对照 | 未稳定加速 |
| [q12_only_b](q12_only_b.md) | [15_pingpong](../intermediate/15_pingpong.md) | [双槽流水中只提前读取 B 首片段](../../src/controls/q12_only_b.cu#L93) | 6.2428 | +4.25% / +4.26% | +4.252% | 对照 | 稳定加速 |
| [c01_no_grid](c01_no_grid.md) | [wgmma_persistent](../../../mainline/report/wgmma_persistent.md) | [每块一个 CTA, 关闭常驻网格](../../src/controls/c01_no_grid.cu) | 4.1724 | -2.75% / -2.94% | -2.844% | 对照 | 有回退 |
| [c02_no_wide](c02_no_wide.md) | [wgmma_persistent](../../../mainline/report/wgmma_persistent.md) | [WGMMA 的 warp N 改回 32](../../src/controls/c02_no_wide.cu) | 4.0501 | +0.35% / -0.33% | +0.007% | 对照 | 主测收益不足 |
| [c03_square](c03_square.md) | [c02_no_wide](c02_no_wide.md) | [WGMMA 采用 128 x 128, 保留 warp N32](../../src/controls/c03_square.cu) | 4.0541 | -0.22% / +0.34% | +0.062% | 对照 | 有回退 |
| [c04_reuse](c04_reuse.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点单独打开共享内存复用](../../src/controls/c04_reuse.cu) | 3.9553 | +0.25% / +0.37% | +0.305% | 对照 | 主测收益不足 |
| [c05_no_flat](c05_no_flat.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点改回连续 N x K 权重](../../src/controls/c05_no_flat.cu) | 4.5623 | -15.01% / -14.91% | -14.958% | 对照 | 有回退 |
| [c06_no_unroll](c06_no_unroll.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点关闭消费端展开](../../src/controls/c06_no_unroll.cu) | 4.0532 | -2.09% / -2.47% | -2.280% | 对照 | 有回退 |
| [c07_advance](c07_advance.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点只改用 B 指针步进](../../src/controls/c07_advance.cu) | 3.9490 | +0.47% / +0.52% | +0.495% | 对照 | 主测收益不足 |
| [c08_permute](c08_permute.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点只开启 B 列置换与对应逆映射](../../src/controls/c08_permute.cu) | 3.9595 | +0.21% / +0.26% | +0.235% | 对照 | 有回退 |
| [c09_raster](c09_raster.md) | [stream_k](../../../mainline/report/stream_k.md) | [终点只开启 M 方向分组 36](../../src/controls/c09_raster.cu) | 3.9803 | +0.07% / -0.93% | -0.430% | 对照 | 有回退 |
