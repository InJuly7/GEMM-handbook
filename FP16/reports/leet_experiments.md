# LeetCUDA 原版还原实验 · FP16 单项实验

**35 个旧版实验保留原依赖和原始采样。** [返回性能主线](leet.md)

[结论和方法](../README.md) · [指标口径](metrics.md)

点击版本看父子两轮数据、反汇编和下一步。正数表示节时。两组输入各两轮都超过 A/A 噪声才标稳定加速。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 判定 |
|---|---|---|---:|---:|---|
| [l00_thread4](l00_thread4.md) | — | [直接读 A/B，每线程 4×8](../leet/experiments/l00_thread4.cu#L10) | 64.1243 | — | 起点 |
| [l01_thread8](l01_thread8.md) | [l00_thread4](l00_thread4.md) | [M 方向每线程 4 行增至 8 行，同一 B 值多复用一倍](../leet/experiments/l01_thread8.cu#L12) | 61.0802 | +4.81% / +4.66% | 稳定加速 |
| [l02_lanes](l02_lanes.md) | [l01_thread8](l01_thread8.md) | [重新分配 lane 的列归属，B 和 C 必须一致](../leet/experiments/l02_lanes.cu#L23) | 61.0704 | -0.08% / +0.12% | 未稳定加速 |
| [l03_stage_a](l03_stage_a.md) | [l02_lanes](l02_lanes.md) | [A 以 K32 经共享内存跨 warp 复用](../leet/experiments/l03_stage_a.cu#L16) | 24.3599 | +60.12% / +60.11% | 稳定加速 |
| [l04_stage_b](l04_stage_b.md) | [l03_stage_a](l03_stage_a.md) | [B 以 K32 经共享内存跨 warp 复用](../leet/experiments/l04_stage_b.cu#L18) | 22.4952 | +7.66% / +7.64% | 稳定加速 |
| [l05_vector_a](l05_vector_a.md) | [l04_stage_b](l04_stage_b.md) | [A 的协作搬运改用 16 B 向量](../leet/experiments/l05_vector_a.cu#L22) | 20.9633 | +6.81% / +6.81% | 稳定加速 |
| [l06_vector_b](l06_vector_b.md) | [l05_vector_a](l05_vector_a.md) | [B 的协作搬运改用 16 B 向量](../leet/experiments/l06_vector_b.cu#L23) | 19.7724 | +5.69% / +5.67% | 稳定加速 |
| [l07_mma](l07_mma.md) | [l06_vector_b](l06_vector_b.md) | [m16n8k16 MMA 及其必需的寄存器片段映射](../leet/experiments/l07_mma.cu#L70) | 8.9922 | +54.51% / +54.54% | 稳定加速 |
| [l08_ld_a](l08_ld_a.md) | [l07_mma](l07_mma.md) | [仅 A 用 ldmatrix.x4](../leet/experiments/l08_ld_a.cu#L56) | 8.4407 | +6.19% / +6.07% | 稳定加速 |
| [l09_ld_b](l09_ld_b.md) | [l08_ld_a](l08_ld_a.md) | [仅 B 改用 ldmatrix.x2.trans](../leet/experiments/l09_ld_b.cu#L61) | 8.9049 | -5.49% / -5.47% | 未稳定加速 |
| [l10_pad_b](l10_pad_b.md) | [l09_ld_b](l09_ld_b.md) | [B 行宽从 128 增至 136](../leet/experiments/l10_pad_b.cu#L30) | 7.1653 | +19.50% / +19.54% | 稳定加速 |
| [l11_xor_a](l11_xor_a.md) | [l10_pad_b](l10_pad_b.md) | [A 按 4 行分组异或列地址，读写使用同一映射](../leet/experiments/l11_xor_a.cu#L34) | 6.9726 | +2.68% / +2.69% | 稳定加速 |
| [l12_async_a](l12_async_a.md) | [l11_xor_a](l11_xor_a.md) | [A 单独使用 cp.async.ca，提交并等待后才能全 CTA 读取](../leet/experiments/l12_async_a.cu#L44) | 7.0731 | -1.41% / -1.47% | 未稳定加速 |
| [l13_async_b](l13_async_b.md) | [l12_async_a](l12_async_a.md) | [B 也使用 cp.async.ca，与 A 共用同一提交组](../leet/experiments/l13_async_b.cu#L45) | 6.3574 | +10.10% / +10.14% | 稳定加速 |
| [l13x_commit](l13x_commit.md) | [l13_async_b](l13_async_b.md) | [每 K16 提交一次，仍在 K32 末尾统一等待](../leet/experiments/l13x_commit.cu#L46) | 6.3457 | +0.14% / +0.14% | 稳定加速 |
| [l14_cg_a](l14_cg_a.md) | [l13_async_b](l13_async_b.md) | [A 跳过 L1](../leet/experiments/l14_cg_a.cu#L45) | 6.3387 | +0.26% / +0.31% | 稳定加速 |
| [l15_cg_b](l15_cg_b.md) | [l14_cg_a](l14_cg_a.md) | [B 跳过 L1](../leet/experiments/l15_cg_b.cu#L12) | 6.4119 | -1.05% / -1.17% | 未稳定加速 |
| [l16_hint_a](l16_hint_a.md) | [l15_cg_b](l15_cg_b.md) | [A 增加 L2 128 B 提示](../leet/experiments/l16_hint_a.cu#L45) | 6.4123 | -0.10% / +0.01% | 未稳定加速 |
| [l17_hint_b](l17_hint_b.md) | [l16_hint_a](l16_hint_a.md) | [B 增加 L2 128 B 提示](../leet/experiments/l17_hint_b.cu#L46) | 6.4042 | +0.11% / +0.14% | 未稳定加速 |
| [l17a_slots](l17a_slots.md) | [l17_hint_b](l17_hint_b.md) | [轮转两块共享缓存，仍在提交后立即等待](../leet/experiments/l17a_slots.cu#L30) | 6.5949 | -2.86% / -2.76% | 未稳定加速 |
| [l18_pingpong](l18_pingpong.md) | [l17a_slots](l17a_slots.md) | [双槽容量不变，提前发下一轮拷贝并在当前计算后等待](../leet/experiments/l18_pingpong.cu#L49) | 6.6816 | -1.31% / -1.41% | 未稳定加速 |
| [l18a_slots3](l18a_slots3.md) | [l18_pingpong](l18_pingpong.md) | [扩大到三级环形缓冲，保持 wait_group 0](../leet/experiments/l18a_slots3.cu#L30) | 6.5144 | +2.52% / +2.51% | 稳定加速 |
| [l19_ring3](l19_ring3.md) | [l18a_slots3](l18a_slots3.md) | [三级缓冲中放宽到 wait_group 1，尾段仍排空](../leet/experiments/l19_ring3.cu#L81) | 6.5132 | +0.03% / -0.02% | 未稳定加速 |
| [l19a_panels](l19a_panels.md) | [l19_ring3](l19_ring3.md) | [显式展开两片 K16，A 与 B 均只用一套寄存器](../leet/experiments/l19a_panels.cu#L51) | 6.5155 | -0.02% / -0.04% | 未稳定加速 |
| [l20_reg_a](l20_reg_a.md) | [l19a_panels](l19a_panels.md) | [K32 内提前读取 A 的第二个 K16 片段](../leet/experiments/l20_reg_a.cu#L51) | 6.7670 | -3.91% / -3.82% | 未稳定加速 |
| [l21_reg_b](l21_reg_b.md) | [l20_reg_a](l20_reg_a.md) | [K32 内提前读取 B 的第二个 K16 片段](../leet/experiments/l21_reg_b.cu#L51) | 6.7678 | +0.02% / -0.06% | 未稳定加速 |
| [l22_next_a](l22_next_a.md) | [l21_reg_b](l21_reg_b.md) | [下一轮开始前先取 A 首片段](../leet/experiments/l22_next_a.cu#L85) | 6.4899 | +4.13% / +4.10% | 稳定加速 |
| [l23_next_b](l23_next_b.md) | [l22_next_a](l22_next_a.md) | [下一轮开始前先取 B 首片段](../leet/experiments/l23_next_b.cu#L85) | 6.1316 | +5.52% / +5.52% | 稳定加速 |
| [l24_snake](l24_snake.md) | [l23_next_b](l23_next_b.md) | [奇数 MMA 行逆序访问列](../leet/experiments/l24_snake.cu#L79) | 6.1868 | -0.92% / -0.88% | 未稳定加速 |
| [l25_stripe](l25_stripe.md) | [l24_snake](l24_snake.md) | [CTA 按 N 方向 2048 列分条](../leet/experiments/l25_stripe.cu#L26) | 6.1207 | +1.09% / +1.04% | 稳定加速 |
| [l26_gather](l26_gather.md) | [l25_stripe](l25_stripe.md) | [四个 lane 用 shuffle 收集，组长按原 32 位粒度写回](../leet/experiments/l26_gather.cu#L119) | 6.2415 | -1.97% / -1.98% | 未稳定加速 |
| [l27_store128](l27_store128.md) | [l26_gather](l26_gather.md) | [组长每次写回 128 位](../leet/experiments/l27_store128.cu#L137) | 6.1231 | +1.89% / +1.90% | 稳定加速 |
| [l28_reuse](l28_reuse.md) | [l27_store128](l27_store128.md) | [复用已失效的 A 寄存器存放收集结果](../leet/experiments/l28_reuse.cu#L119) | 6.1237 | -0.02% / +0.03% | 未稳定加速 |
| [l29_copy_order](l29_copy_order.md) | [l28_reuse](l28_reuse.md) | [按上游顺序先发 A 两片再发 B 两片，仍为一个组](../leet/experiments/l29_copy_order.cu#L42) | 6.1321 | -0.21% / -0.14% | 未稳定加速 |
| [l_ref](l_ref.md) | — | [未经算法改动的 LeetCUDA 原始特化](../leet/experiments/l_ref.cu#L98) | 6.1920 | — | 原版参照 |
