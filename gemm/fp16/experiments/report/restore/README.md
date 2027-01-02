# FP16 · 原版还原实验

[返回 FP16 主线](../../../mainline/report/README.md)

[结论和方法](../../../README.md) · [指标口径](../../../mainline/report/metrics.md)

正数表示节时. LeetCUDA 沿用历史两组两序判定, Humming 用[独立版主测与保护规则](../standalone/README.md).

| 版本 | 直接基线 | 实验内容 | 随机 ms | 正序 / 逆序节时 | 判定 |
|---|---|---|---:|---:|---|
| [g00_transpose](g00_transpose.md) | - | [MMA, B 为连续的 N x K, 独立写回缓存](../../src/restore/g00_transpose.cu) | 7.0699 | - | 起点 |
| [g01_flat](g01_flat.md) | [g00_transpose](g00_transpose.md) | [只把 B 从 N x K 改排成 K/8 x N x 8](../../src/restore/g01_flat.cu) | 6.5895 | +6.80% / +6.79% | 初测通过, 未独立复测 |
| [g02_reuse](g02_reuse.md) | [g01_flat](g01_flat.md) | [共享内存由独立分配改为主循环与写回复用](../../src/restore/g02_reuse.cu) | 6.5914 | -0.03% / -0.02% | 主测收益不足 |
| [g03_ring](g03_ring.md) | [g02_reuse](g02_reuse.md) | [双级共享内存改为三级](../../src/restore/g03_ring.cu) | 6.0341 | +8.46% / +8.45% | 初测通过, 未独立复测 |
| [g04_unroll](g04_unroll.md) | [g03_ring](g03_ring.md) | [展开消费端完整的三级循环](../../src/restore/g04_unroll.cu) | 5.9499 | +1.40% / +1.39% | 主测收益不足 |
| [h00_mma](h00_mma.md) | [g04_unroll](g04_unroll.md) | [按 K 步进滚动 B 指针, 恢复原加载器](../../src/restore/h00_mma.cu) | 5.9461 | +0.06% / +0.06% | 主测收益不足 |
| [h01_persistent](h01_persistent.md) | [h00_mma](h00_mma.md) | [常驻 156 个 CTA 依次领取输出块](../../src/restore/h01_persistent.cu) | 5.9692 | -0.35% / -0.43% | 主测收益不足 |
| [h02_cta](h02_cta.md) | [h01_persistent](h01_persistent.md) | [等面积 CTA 改为 64 x 256](../../src/restore/h02_cta.cu) | 5.9882 | -0.35% / -0.29% | 主测收益不足 |
| [h03_warp](h03_warp.md) | [h02_cta](h02_cta.md) | [warp N 从 32 增至 64, 线程数随覆盖范围调整](../../src/restore/h03_warp.cu) | 5.9798 | +0.13% / +0.15% | 主测收益不足 |
| [h03a_ss](h03a_ss.md) | [h03_warp](h03_warp.md) | [WGMMA SS, 先保留线性 B 列序与相应输出映射](../../src/restore/h03a_ss.cu) | 4.0586 | +32.13% / +32.18% | 初测通过, 未独立复测 |
| [h04_wgmma](h04_wgmma.md) | [h03a_ss](h03a_ss.md) | [B 写入共享内存时置换列, C 的逆映射同步调整](../../src/restore/h04_wgmma.cu) | 4.1018 | +0.01% / -2.39% | 换序或换批复测 |
| [h04a_barrier](h04a_barrier.md) | [h04_wgmma](h04_wgmma.md) | [仅更换 cp.async 完成协议, mbarrier 记录各组到达](../../src/restore/h04a_barrier.cu) | 4.0709 | -0.04% / +1.71% | 主测收益不足 |
| [h05_tma_a](h05_tma_a.md) | [h04a_barrier](h04a_barrier.md) | [A 经 TMA 载入及对应 mbarrier](../../src/restore/h05_tma_a.cu) | 4.1116 | -1.13% / -0.75% | 有回退 |
| [h05a_prefetch_a](h05a_prefetch_a.md) | [h05_tma_a](h05_tma_a.md) | [对 A 单独发起 TMA L2 数据预取](../../src/restore/h05a_prefetch_a.cu) | 4.1155 | -0.13% / -0.24% | 主测收益不足 |
| [h06_tma_b](h06_tma_b.md) | [h05a_prefetch_a](h05a_prefetch_a.md) | [B 经五维 TMA 描述符载入](../../src/restore/h06_tma_b.cu) | 4.0821 | -0.28% / +1.57% | 主测收益不足 |
| [h07_tma_scale](h07_tma_scale.md) | [h06_tma_b](h06_tma_b.md) | [通道尺度改为 TMA 加载](../../src/restore/h07_tma_scale.cu) | 4.0569 | +1.58% / +0.02% | 主测收益不足 |
| [h07a_prefetch_scale](h07a_prefetch_scale.md) | [h07_tma_scale](h07_tma_scale.md) | [增加尺度张量的 TMA L2 数据预取](../../src/restore/h07a_prefetch_scale.cu) | 4.0584 | -0.03% / -0.04% | 主测收益不足 |
| [h08_tma_c](h08_tma_c.md) | [h07a_prefetch_scale](h07a_prefetch_scale.md) | [C 用 TMA 写回和对应的完成协议](../../src/restore/h08_tma_c.cu) | 4.0677 | -0.21% / -0.37% | 主测收益不足 |
| [h09_roles](h09_roles.md) | [h08_tma_c](h08_tma_c.md) | [两组 warp 分担搬运和计算, 各 128 寄存器](../../src/restore/h09_roles.cu) | 4.0591 | +0.45% / +0.06% | 主测收益不足 |
| [h09a_unroll](h09a_unroll.md) | [h09_roles](h09_roles.md) | [展开专职生产者的三级循环](../../src/restore/h09a_unroll.cu) | 4.0405 | +0.10% / +0.44% | 主测收益不足 |
| [h10_registers](h10_registers.md) | [h09a_unroll](h09a_unroll.md) | [生产者和消费者预算改成 24 与 232](../../src/restore/h10_registers.cu) | 4.0410 | -0.01% / +0.00% | 主测收益不足 |
| [h11_raster](h11_raster.md) | [h10_registers](h10_registers.md) | [M 方向每 36 个块分组](../../src/restore/h11_raster.cu) | 4.0437 | -0.06% / -0.06% | 有回退 |
| [h11a_atomic](h11a_atomic.md) | [h11_raster](h11_raster.md) | [尾波按 K 分工, 首段 TMA 写回, 其他分片用 half2 原子加](../../src/restore/h11a_atomic.cu) | 3.9386 | +2.56% / +2.61% | 初测通过, 未独立复测 |
| [h12_stream](h12_stream.md) | [h11a_atomic](h11a_atomic.md) | [保持 K 切分和发布协议, 部分和改用 TMA reduce.add](../../src/restore/h12_stream.cu) | 3.9370 | +0.04% / +0.05% | 主测收益不足 |
| [s00_ss](s00_ss.md) | [h01_persistent](h01_persistent.md) | [方形 CTA 改用 WGMMA SS, 保留线性列序与 CTA 写回](../../src/restore/s00_ss.cu) | 4.0461 | +32.19% / +32.24% | 初测通过, 未独立复测 |
| [s00a_store](s00a_store.md) | [s00_ss](s00_ss.md) | [写回按 warpgroup 同步, 各写 64 行](../../src/restore/s00a_store.cu) | 4.0493 | -0.11% / -0.04% | 主测收益不足 |
| [s01_permute](s01_permute.md) | [s00a_store](s00a_store.md) | [B 共享列置换与逆映射](../../src/restore/s01_permute.cu) | 4.0460 | +0.11% / +0.05% | 主测收益不足 |
| [s02_stream](s02_stream.md) | [s01_permute](s01_permute.md) | [尾波 Stream-K 及必要的部分和归约](../../src/restore/s02_stream.cu) | 3.9295 | +2.88% / +2.88% | 主测收益不足 |
| [s03_raster](s03_raster.md) | [s02_stream](s02_stream.md) | [M 方向分组改为 8](../../src/restore/s03_raster.cu) | 3.9269 | +0.07% / +0.06% | 主测收益不足 |
| [s04_wait](s04_wait.md) | [s03_raster](s03_raster.md) | [拆开 WGMMA 发射和等待](../../src/restore/s04_wait.cu) | 3.9287 | -0.07% / -0.02% | 主测收益不足 |
| [x01_plain_a](x01_plain_a.md) | [h12_stream](h12_stream.md) | [消融 A 的 64 B swizzle, TMA 和 WGMMA 同步改为线性 K8 平面](../../src/restore/x01_plain_a.cu) | 3.9427 | -0.39% / -0.06% | 换序或换批复测 |
| [x02_plain_c](x02_plain_c.md) | [h12_stream](h12_stream.md) | [消融 C 的 128 B swizzle, 写入坐标和 TMA 描述符同时调整](../../src/restore/x02_plain_c.cu) | 3.9550 | -0.46% / -0.47% | 有回退 |
| [x03_early_scale](x03_early_scale.md) | [h12_stream](h12_stream.md) | [把通道尺度的实际载入移到分片首轮, 保留原有 L2 预取](../../src/restore/x03_early_scale.cu) | 3.9376 | -0.03% / -0.02% | 主测收益不足 |
| [x04_grid78](x04_grid78.md) | [h11_raster](h11_raster.md) | [整块调度只启动 78 个常驻 CTA, 保持编译时资源约束](../../src/restore/x04_grid78.cu) | 4.2411 | -5.09% / -4.79% | 有回退 |
| [x05_bounds](x05_bounds.md) | [h08_tma_c](h08_tma_c.md) | [移除每 SM 至少两个 CTA 的编译提示, 保持 156 个 CTA](../../src/restore/x05_bounds.cu) | 4.0741 | -0.51% / +0.16% | 换序或换批复测 |
| [l00_thread4](l00_thread4.md) | — | [直接读 A/B，每线程 4×8](../../src/restore/l00_thread4.cu#L16) | 64.1243 | — | 起点 |
| [l01_thread8](l01_thread8.md) | [l00_thread4](l00_thread4.md) | [M 方向每线程 4 行增至 8 行，同一 B 值多复用一倍](../../src/restore/l01_thread8.cu#L18) | 61.0802 | +4.81% / +4.66% | 稳定加速 |
| [l02_lanes](l02_lanes.md) | [l01_thread8](l01_thread8.md) | [重新分配 lane 的列归属，B 和 C 必须一致](../../src/restore/l02_lanes.cu#L29) | 61.0704 | -0.08% / +0.12% | 未稳定加速 |
| [l03_stage_a](l03_stage_a.md) | [l02_lanes](l02_lanes.md) | [A 以 K32 经共享内存跨 warp 复用](../../src/restore/l03_stage_a.cu#L23) | 24.3599 | +60.12% / +60.11% | 稳定加速 |
| [l04_stage_b](l04_stage_b.md) | [l03_stage_a](l03_stage_a.md) | [B 以 K32 经共享内存跨 warp 复用](../../src/restore/l04_stage_b.cu#L24) | 22.4952 | +7.66% / +7.64% | 稳定加速 |
| [l05_vector_a](l05_vector_a.md) | [l04_stage_b](l04_stage_b.md) | [A 的协作搬运改用 16 B 向量](../../src/restore/l05_vector_a.cu#L28) | 20.9633 | +6.81% / +6.81% | 稳定加速 |
| [l06_vector_b](l06_vector_b.md) | [l05_vector_a](l05_vector_a.md) | [B 的协作搬运改用 16 B 向量](../../src/restore/l06_vector_b.cu#L29) | 19.7724 | +5.69% / +5.67% | 稳定加速 |
| [l07_mma](l07_mma.md) | [l06_vector_b](l06_vector_b.md) | [m16n8k16 MMA 及其必需的寄存器片段映射](../../src/restore/l07_mma.cu#L76) | 8.9922 | +54.51% / +54.54% | 稳定加速 |
| [l08_ld_a](l08_ld_a.md) | [l07_mma](l07_mma.md) | [仅 A 用 ldmatrix.x4](../../src/restore/l08_ld_a.cu#L62) | 8.4407 | +6.19% / +6.07% | 稳定加速 |
| [l09_ld_b](l09_ld_b.md) | [l08_ld_a](l08_ld_a.md) | [仅 B 改用 ldmatrix.x2.trans](../../src/restore/l09_ld_b.cu#L67) | 8.9049 | -5.49% / -5.47% | 未稳定加速 |
| [l10_pad_b](l10_pad_b.md) | [l09_ld_b](l09_ld_b.md) | [B 行宽从 128 增至 136](../../src/restore/l10_pad_b.cu#L36) | 7.1653 | +19.50% / +19.54% | 稳定加速 |
| [l11_xor_a](l11_xor_a.md) | [l10_pad_b](l10_pad_b.md) | [A 按 4 行分组异或列地址，读写使用同一映射](../../src/restore/l11_xor_a.cu#L40) | 6.9726 | +2.68% / +2.69% | 稳定加速 |
| [l12_async_a](l12_async_a.md) | [l11_xor_a](l11_xor_a.md) | [A 单独使用 cp.async.ca，提交并等待后才能全 CTA 读取](../../src/restore/l12_async_a.cu#L50) | 7.0731 | -1.41% / -1.47% | 未稳定加速 |
| [l13_async_b](l13_async_b.md) | [l12_async_a](l12_async_a.md) | [B 也使用 cp.async.ca，与 A 共用同一提交组](../../src/restore/l13_async_b.cu#L51) | 6.3574 | +10.10% / +10.14% | 稳定加速 |
| [l13x_commit](l13x_commit.md) | [l13_async_b](l13_async_b.md) | [每 K16 提交一次，仍在 K32 末尾统一等待](../../src/restore/l13x_commit.cu#L52) | 6.3457 | +0.14% / +0.14% | 稳定加速 |
| [l14_cg_a](l14_cg_a.md) | [l13_async_b](l13_async_b.md) | [A 跳过 L1](../../src/restore/l14_cg_a.cu#L51) | 6.3387 | +0.26% / +0.31% | 稳定加速 |
| [l15_cg_b](l15_cg_b.md) | [l14_cg_a](l14_cg_a.md) | [B 跳过 L1](../../src/restore/l15_cg_b.cu#L12) | 6.4119 | -1.05% / -1.17% | 未稳定加速 |
| [l16_hint_a](l16_hint_a.md) | [l15_cg_b](l15_cg_b.md) | [A 增加 L2 128 B 提示](../../src/restore/l16_hint_a.cu#L51) | 6.4123 | -0.10% / +0.01% | 未稳定加速 |
| [l17_hint_b](l17_hint_b.md) | [l16_hint_a](l16_hint_a.md) | [B 增加 L2 128 B 提示](../../src/restore/l17_hint_b.cu#L52) | 6.4042 | +0.11% / +0.14% | 未稳定加速 |
| [l17a_slots](l17a_slots.md) | [l17_hint_b](l17_hint_b.md) | [轮转两块共享缓存，仍在提交后立即等待](../../src/restore/l17a_slots.cu#L36) | 6.5949 | -2.86% / -2.76% | 未稳定加速 |
| [l18_pingpong](l18_pingpong.md) | [l17a_slots](l17a_slots.md) | [双槽容量不变，提前发下一轮拷贝并在当前计算后等待](../../src/restore/l18_pingpong.cu#L55) | 6.6816 | -1.31% / -1.41% | 未稳定加速 |
| [l18a_slots3](l18a_slots3.md) | [l18_pingpong](l18_pingpong.md) | [扩大到三级环形缓冲，保持 wait_group 0](../../src/restore/l18a_slots3.cu#L36) | 6.5144 | +2.52% / +2.51% | 稳定加速 |
| [l19_ring3](l19_ring3.md) | [l18a_slots3](l18a_slots3.md) | [三级缓冲中放宽到 wait_group 1，尾段仍排空](../../src/restore/l19_ring3.cu#L87) | 6.5132 | +0.03% / -0.02% | 未稳定加速 |
| [l19a_panels](l19a_panels.md) | [l19_ring3](l19_ring3.md) | [显式展开两片 K16，A 与 B 均只用一套寄存器](../../src/restore/l19a_panels.cu#L57) | 6.5155 | -0.02% / -0.04% | 未稳定加速 |
| [l20_reg_a](l20_reg_a.md) | [l19a_panels](l19a_panels.md) | [K32 内提前读取 A 的第二个 K16 片段](../../src/restore/l20_reg_a.cu#L57) | 6.7670 | -3.91% / -3.82% | 未稳定加速 |
| [l21_reg_b](l21_reg_b.md) | [l20_reg_a](l20_reg_a.md) | [K32 内提前读取 B 的第二个 K16 片段](../../src/restore/l21_reg_b.cu#L57) | 6.7678 | +0.02% / -0.06% | 未稳定加速 |
| [l22_next_a](l22_next_a.md) | [l21_reg_b](l21_reg_b.md) | [下一轮开始前先取 A 首片段](../../src/restore/l22_next_a.cu#L91) | 6.4899 | +4.13% / +4.10% | 稳定加速 |
| [l23_next_b](l23_next_b.md) | [l22_next_a](l22_next_a.md) | [下一轮开始前先取 B 首片段](../../src/restore/l23_next_b.cu#L91) | 6.1316 | +5.52% / +5.52% | 稳定加速 |
| [l24_snake](l24_snake.md) | [l23_next_b](l23_next_b.md) | [奇数 MMA 行逆序访问列](../../src/restore/l24_snake.cu#L85) | 6.1868 | -0.92% / -0.88% | 未稳定加速 |
| [l25_stripe](l25_stripe.md) | [l24_snake](l24_snake.md) | [CTA 按 N 方向 2048 列分条](../../src/restore/l25_stripe.cu#L32) | 6.1207 | +1.09% / +1.04% | 稳定加速 |
| [l26_gather](l26_gather.md) | [l25_stripe](l25_stripe.md) | [四个 lane 用 shuffle 收集，组长按原 32 位粒度写回](../../src/restore/l26_gather.cu#L125) | 6.2415 | -1.97% / -1.98% | 未稳定加速 |
| [l27_store128](l27_store128.md) | [l26_gather](l26_gather.md) | [组长每次写回 128 位](../../src/restore/l27_store128.cu#L143) | 6.1231 | +1.89% / +1.90% | 稳定加速 |
| [l28_reuse](l28_reuse.md) | [l27_store128](l27_store128.md) | [复用已失效的 A 寄存器存放收集结果](../../src/restore/l28_reuse.cu#L125) | 6.1237 | -0.02% / +0.03% | 未稳定加速 |
| [l29_copy_order](l29_copy_order.md) | [l28_reuse](l28_reuse.md) | [按上游顺序先发 A 两片再发 B 两片，仍为一个组](../../src/restore/l29_copy_order.cu#L48) | 6.1321 | -0.21% / -0.14% | 未稳定加速 |
| [l_ref](l_ref.md) | — | [未经算法改动的 LeetCUDA 原始特化](../../src/restore/l_ref.cu#L104) | 6.1920 | — | 原版参照 |
