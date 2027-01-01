# 按主线查 FP16 实验

[维护方法](MAINTENANCE.md) | [独立还原和历史实验](README.md)

[next_a 重选与补丁](report/reselection/README.md). 预排分支统一从 next_a 查找, 原采集批首直接基线为 -, 另有对 next_a 的失败配对. 对照保留实验当时的来源 (可能已归档), 直接基线使用测量 ID. 同一主线下的实验可能采用不同基线, 不能据此直接排序.

| 主线来源 | 实验源码 | 直接基线 | 方向 | 改动 | 记录 |
|---|---|---|---|---|---|
| [11_xor_a](../experiments/src/intermediate/11_xor_a.cu) | [q03_async_a](src/controls/q03_async_a.cu) | [p10_xor_a](../experiments/src/intermediate/11_xor_a.cu) | async-copy | A 单独使用 cp.async.ca, 提交并等待后才能全 CTA 读取 | [报告](report/controls/q03_async_a.md) |
| [15_pingpong](../experiments/src/intermediate/15_pingpong.cu) | [q12_only_b](src/controls/q12_only_b.cu) | [p14_pingpong](../experiments/src/intermediate/15_pingpong.cu) | software-prefetch | 双槽流水中只提前读取 B 首片段 | [报告](report/controls/q12_only_b.md) |
| [dual_async](../mainline/dual_async.cu) | [p13_slots](src/intermediate/14_slots.cu) | [p12_async_a](../mainline/dual_async.cu) | smem-double-buffer | 轮转两块共享缓存，仍在提交后立即等待 | [归档报告](report/intermediate/14_slots.md) |
| [dual_async](../mainline/dual_async.cu) | [p14_pingpong](src/intermediate/15_pingpong.cu) | [p13_slots](../experiments/src/intermediate/14_slots.cu) | software-prefetch | 双槽容量不变，提前发下一轮拷贝并在当前计算后等待 | [归档报告](report/intermediate/15_pingpong.md) |
| [dual_async](../mainline/dual_async.cu) | [q04_stripe](src/controls/q04_stripe.cu) | [p12_async_a](../mainline/dual_async.cu) | block-swizzle | CTA 按 N 方向 2048 列分条 | [报告](report/controls/q04_stripe.md) |
| [dual_async](../mainline/dual_async.cu) | [q05_no_ld_b](src/controls/q05_no_ld_b.cu) | [p12_async_a](../mainline/dual_async.cu) | matrix-fragment-load | 双路异步搬运下改回手动拼装 B 片段 | [报告](report/controls/q05_no_ld_b.md) |
| [ldmatrix_a](../mainline/ldmatrix_a.cu) | [q02_ld_b](src/controls/q02_ld_b.cu) | [p07_ld_a](../mainline/ldmatrix_a.cu) | matrix-fragment-load | 仅 B 改用 ldmatrix.x2.trans | [报告](report/controls/q02_ld_b.md) |
| [next_a](../mainline/next_a.cu) | [m00_base](src/intermediate/mma_prepacked.cu) | - | baseline | MMA，连续 N×K 权重，独立写回缓存 | [归档报告](report/intermediate/mma_prepacked.md) |
| [next_a](../mainline/next_a.cu) | [m01_flat](src/intermediate/18_flat_b.cu) | [m00_base](../experiments/src/intermediate/mma_prepacked.cu) | layout-transform | B 改排为 K/8×N×8，匹配读取坐标 | [归档报告](report/intermediate/18_flat_b.md) |
| [next_a](../mainline/next_a.cu) | [m02_ring](src/intermediate/19_three_stages.cu) | [m01_flat](../experiments/src/intermediate/18_flat_b.cu) | multistage-pipeline | K32 流水从两级改为三级 | [归档报告](report/intermediate/19_three_stages.md) |
| [next_a](../mainline/next_a.cu) | [m03_unroll](src/intermediate/consumer_unroll.cu) | [m02_ring](../experiments/src/intermediate/19_three_stages.cu) | loop-unroll | 展开消费端三级循环 | [归档报告](report/intermediate/consumer_unroll.md) |
| [next_a](../mainline/next_a.cu) | [m04_persistent](src/intermediate/21_persistent.cu) | [m03_unroll](../experiments/src/intermediate/consumer_unroll.cu) | persistent-scheduling | 固定 156 个常驻 CTA 领取任务 | [归档报告](report/intermediate/21_persistent.md) |
| [next_a](../mainline/next_a.cu) | [m05_cta](src/intermediate/22_cta_64x256.cu) | [m04_persistent](../experiments/src/intermediate/21_persistent.cu) | cta-tiling | CTA 从 128×128 改为 64×256 | [归档报告](report/intermediate/22_cta_64x256.md) |
| [next_a](../mainline/next_a.cu) | [m06_warp](src/intermediate/23_warp_n64.cu) | [m05_cta](../experiments/src/intermediate/22_cta_64x256.cu) | warp-mma-tiling | Warp N 从 32 扩到 64，匹配线程数 | [归档报告](report/intermediate/23_warp_n64.md) |
| [next_a](../mainline/next_a.cu) | [m07_ss](src/intermediate/wgmma_persistent.cu) | [m06_warp](../experiments/src/intermediate/23_warp_n64.cu) | tensor-core-dispatch | MMA 切换到 WGMMA SS，保持 B 的线性列序 | [归档报告](report/intermediate/wgmma_persistent.md) |
| [next_a](../mainline/next_a.cu) | [m08_stream](src/intermediate/stream_k.cu) | [m07_ss](../experiments/src/intermediate/wgmma_persistent.cu) | work-partition | 尾波分 K，使用 half2 原子累加并复位锁 | [归档报告](report/intermediate/stream_k.md) |
| [next_a](../mainline/next_a.cu) | [q06_no_overlap](src/controls/q06_no_overlap.cu) | [p15_next_a](../mainline/next_a.cu) | software-prefetch | 保留双槽与 A 首片先读, 关闭下一块提前搬运 | [报告](report/controls/q06_no_overlap.md) |
| [next_a](../mainline/next_a.cu) | [q07_slots3](src/controls/q07_slots3.cu) | [p15_next_a](../mainline/next_a.cu) | multistage-pipeline | 扩大到三级环形缓冲, 保持 wait_group 0 | [报告](report/controls/q07_slots3.md) |
| [next_a](../mainline/next_a.cu) | [q08_wait1](src/controls/q08_wait1.cu) | [q07_slots3](../experiments/src/controls/q07_slots3.cu) | async-granularity | 三级缓冲中放宽到 wait_group 1, 尾段仍排空 | [报告](report/controls/q08_wait1.md) |
| [next_a](../mainline/next_a.cu) | [q09_next_b](src/controls/q09_next_b.cu) | [p15_next_a](../mainline/next_a.cu) | software-prefetch | 下一轮开始前先取 B 首片段 | [报告](report/controls/q09_next_b.md) |
| [next_a](../mainline/next_a.cu) | [q10_stripe](src/controls/q10_stripe.cu) | [p15_next_a](../mainline/next_a.cu) | block-swizzle | CTA 按 N 方向 2048 列分条 | [报告](report/controls/q10_stripe.md) |
| [next_a](../mainline/next_a.cu) | [q11_scalar_b](src/controls/q11_scalar_b.cu) | [p15_next_a](../mainline/next_a.cu) | matrix-fragment-load | 双槽流水下改回手动拼装 B 片段 | [报告](report/controls/q11_scalar_b.md) |
| [next_a](../mainline/next_a.cu) | [wgmma_wide](src/intermediate/wgmma_wide.cu) | [m03_unroll](../experiments/src/intermediate/consumer_unroll.cu) | cta-tiling+warp-mma-tiling+tensor-core-dispatch | 宽 CTA, 宽 warp 与 WGMMA SS, 保持每块一个 CTA | [归档报告](report/intermediate/wgmma_wide.md) |
| [pad_b](../mainline/pad_b.cu) | [p09_ld_b](src/intermediate/10_ld_b.cu) | [p08_pad_b](../mainline/pad_b.cu) | matrix-fragment-load | 仅 B 改用 ldmatrix.x2.trans | [归档报告](report/intermediate/10_ld_b.md) |
| [pad_b](../mainline/pad_b.cu) | [p10_xor_a](src/intermediate/11_xor_a.cu) | [p09_ld_b](../experiments/src/intermediate/10_ld_b.cu) | smem-swizzle | A 按 4 行分组异或列地址，读写使用同一映射 | [归档报告](report/intermediate/11_xor_a.md) |
| [pad_b](../mainline/pad_b.cu) | [p11_async_b](src/intermediate/12_async_b.cu) | [p10_xor_a](../experiments/src/intermediate/11_xor_a.cu) | async-copy | B 先用 cp.async.ca，每 K32 提交并等待一组 | [归档报告](report/intermediate/12_async_b.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c04_reuse](src/controls/c04_reuse.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | smem-storage-reuse | 终点单独打开共享内存复用 | [报告](report/controls/c04_reuse.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c05_no_flat](src/controls/c05_no_flat.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | layout-transform | 终点改回连续 N x K 权重 | [报告](report/controls/c05_no_flat.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c06_no_unroll](src/controls/c06_no_unroll.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | loop-unroll | 终点关闭消费端展开 | [报告](report/controls/c06_no_unroll.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c07_advance](src/controls/c07_advance.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | index-simplification | 终点只改用 B 指针步进 | [报告](report/controls/c07_advance.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c08_permute](src/controls/c08_permute.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | layout-transform | 终点只开启 B 列置换与对应逆映射 | [报告](report/controls/c08_permute.md) |
| [stream_k](../experiments/src/intermediate/stream_k.cu) | [c09_raster](src/controls/c09_raster.cu) | [m08_stream](../experiments/src/intermediate/stream_k.cu) | block-swizzle | 终点只开启 M 方向分组 36 | [报告](report/controls/c09_raster.md) |
| [vector_b](../mainline/vector_b.cu) | [q01_lanes](src/controls/q01_lanes.cu) | [p05_vector_b](../mainline/vector_b.cu) | coalesced-access | 共享分块和向量加载后, 单独重排 SIMT 的 B/C 列归属 | [报告](report/controls/q01_lanes.md) |
| [wgmma_persistent](../experiments/src/intermediate/wgmma_persistent.cu) | [c01_no_grid](src/controls/c01_no_grid.cu) | [m07_ss](../experiments/src/intermediate/wgmma_persistent.cu) | persistent-scheduling | 每块一个 CTA, 关闭常驻网格 | [报告](report/controls/c01_no_grid.md) |
| [wgmma_persistent](../experiments/src/intermediate/wgmma_persistent.cu) | [c02_no_wide](src/controls/c02_no_wide.cu) | [m07_ss](../experiments/src/intermediate/wgmma_persistent.cu) | warp-mma-tiling | WGMMA 的 warp N 改回 32 | [报告](report/controls/c02_no_wide.md) |
| [wgmma_persistent](../experiments/src/intermediate/wgmma_persistent.cu) | [c03_square](src/controls/c03_square.cu) | [c02_no_wide](../experiments/src/controls/c02_no_wide.cu) | cta-tiling | WGMMA 采用 128 x 128, 保留 warp N32 | [报告](report/controls/c03_square.md) |
