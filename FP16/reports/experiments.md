# Humming 原版还原实验 · FP16 单项实验

**这 35 个文件保留旧版依赖，仅用于原版覆盖与对照。** [返回性能主线](humming.md)

[结论和方法](../README.md) · [指标口径](metrics.md)

点击版本看父子两轮数据、反汇编和下一步。正数表示节时。两组输入各两轮都超过 A/A 噪声才标稳定加速。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 判定 |
|---|---|---|---:|---:|---|
| [g00_transpose](g00_transpose.md) | — | [MMA，B 为连续的 N×K，独立写回缓存](../humming/experiments/g00_transpose.cu#L147) | 6.0843 | — | 起点 |
| [g01_flat](g01_flat.md) | [g00_transpose](g00_transpose.md) | [只把 B 从 N×K 改排成 K/8×N×8](../humming/experiments/g01_flat.cu#L35) | 6.0439 | +0.74% / +0.63% | 稳定加速 |
| [g02_reuse](g02_reuse.md) | [g01_flat](g01_flat.md) | [共享内存由独立分配改为主循环与写回复用](../humming/experiments/g02_reuse.cu#L126) | 6.0418 | +0.04% / +0.03% | 未稳定加速 |
| [g03_ring](g03_ring.md) | [g02_reuse](g02_reuse.md) | [双级共享内存改为三级](../humming/experiments/g03_ring.cu#L97) | 6.0777 | -0.58% / -0.62% | 未稳定加速 |
| [g04_unroll](g04_unroll.md) | [g03_ring](g03_ring.md) | [展开消费端完整的三级循环](../humming/experiments/g04_unroll.cu#L99) | 5.9474 | +2.11% / +2.18% | 稳定加速 |
| [h00_mma](h00_mma.md) | [g04_unroll](g04_unroll.md) | [按 K 步进滚动 B 指针，恢复原加载器](../humming/experiments/h00_mma.cu#L163) | 5.9390 | +0.20% / +0.13% | 稳定加速 |
| [h01_persistent](h01_persistent.md) | [h00_mma](h00_mma.md) | [常驻 156 个 CTA 依次领取输出块](../humming/experiments/h01_persistent.cu#L18) | 5.9692 | -0.40% / -0.54% | 未稳定加速 |
| [h02_cta](h02_cta.md) | [h01_persistent](h01_persistent.md) | [等面积 CTA 改为 64×256](../humming/experiments/h02_cta.cu#L18) | 6.0438 | -1.48% / -1.09% | 未稳定加速 |
| [h03_warp](h03_warp.md) | [h02_cta](h02_cta.md) | [warp N 从 32 增至 64，线程数随覆盖范围调整](../humming/experiments/h03_warp.cu#L18) | 6.0126 | +0.71% / +0.31% | 稳定加速 |
| [h03a_ss](h03a_ss.md) | [h03_warp](h03_warp.md) | [WGMMA SS，先保留线性 B 列序与相应输出映射](../humming/experiments/h03a_ss.cu#L22) | 4.0698 | +32.22% / +32.38% | 稳定加速 |
| [h04_wgmma](h04_wgmma.md) | [h03a_ss](h03a_ss.md) | [B 写入共享内存时置换列，C 的逆映射同步调整](../humming/experiments/h04_wgmma.cu#L150) | 4.0680 | +0.05% / +0.04% | 未稳定加速 |
| [h04a_barrier](h04a_barrier.md) | [h04_wgmma](h04_wgmma.md) | [仅更换 cp.async 完成协议，mbarrier 记录各组到达](../humming/experiments/h04a_barrier.cu#L84) | 4.0885 | -0.51% / -0.50% | 未稳定加速 |
| [h05_tma_a](h05_tma_a.md) | [h04a_barrier](h04a_barrier.md) | [A 经 TMA 载入及对应 mbarrier](../humming/experiments/h05_tma_a.cu#L85) | 4.1181 | -0.58% / -0.80% | 未稳定加速 |
| [h05a_prefetch_a](h05a_prefetch_a.md) | [h05_tma_a](h05_tma_a.md) | [对 A 单独发起 TMA L2 数据预取](../humming/experiments/h05a_prefetch_a.cu#L244) | 4.1263 | -0.33% / -0.13% | 未稳定加速 |
| [h06_tma_b](h06_tma_b.md) | [h05a_prefetch_a](h05a_prefetch_a.md) | [B 经五维 TMA 描述符载入](../humming/experiments/h06_tma_b.cu#L88) | 4.1347 | -0.19% / -0.21% | 未稳定加速 |
| [h07_tma_scale](h07_tma_scale.md) | [h06_tma_b](h06_tma_b.md) | [通道尺度改为 TMA 加载](../humming/experiments/h07_tma_scale.cu#L90) | 4.1506 | -0.44% / -0.31% | 未稳定加速 |
| [h07a_prefetch_scale](h07a_prefetch_scale.md) | [h07_tma_scale](h07_tma_scale.md) | [增加尺度张量的 TMA L2 数据预取](../humming/experiments/h07a_prefetch_scale.cu#L245) | 4.1451 | +0.14% / +0.09% | 稳定加速 |
| [h08_tma_c](h08_tma_c.md) | [h07a_prefetch_scale](h07a_prefetch_scale.md) | [C 用 TMA 写回和对应的完成协议](../humming/experiments/h08_tma_c.cu#L89) | 4.1583 | -0.27% / -0.37% | 未稳定加速 |
| [h09_roles](h09_roles.md) | [h08_tma_c](h08_tma_c.md) | [两组 warp 分担搬运和计算，各 128 寄存器](../humming/experiments/h09_roles.cu#L208) | 4.1681 | -0.24% / -0.24% | 未稳定加速 |
| [h09a_unroll](h09a_unroll.md) | [h09_roles](h09_roles.md) | [展开专职生产者的三级循环](../humming/experiments/h09a_unroll.cu#L73) | 4.1596 | +0.21% / -0.10% | 未稳定加速 |
| [h10_registers](h10_registers.md) | [h09a_unroll](h09a_unroll.md) | [生产者和消费者预算改成 24 与 232](../humming/experiments/h10_registers.cu#L75) | 4.1569 | +0.03% / +0.40% | 未稳定加速 |
| [h11_raster](h11_raster.md) | [h10_registers](h10_registers.md) | [M 方向每 36 个块分组](../humming/experiments/h11_raster.cu#L95) | 4.1472 | +0.23% / +0.23% | 稳定加速 |
| [h11a_atomic](h11a_atomic.md) | [h11_raster](h11_raster.md) | [尾波按 K 分工，首段 TMA 写回，其他分片用 half2 原子加](../humming/experiments/h11a_atomic.cu#L43) | 3.9662 | +4.30% / +4.35% | 稳定加速 |
| [h12_stream](h12_stream.md) | [h11a_atomic](h11a_atomic.md) | [保持 K 切分和发布协议，部分和改用 TMA reduce.add](../humming/experiments/h12_stream.cu#L168) | 3.9597 | +0.18% / +0.13% | 稳定加速 |
| [s00_ss](s00_ss.md) | [h01_persistent](h01_persistent.md) | [方形 CTA 改用 WGMMA SS，保留线性列序与 CTA 写回](../humming/experiments/s00_ss.cu#L22) | 4.0523 | +32.17% / +31.88% | 稳定加速 |
| [s00a_store](s00a_store.md) | [s00_ss](s00_ss.md) | [写回按 warpgroup 同步，各写 64 行](../humming/experiments/s00a_store.cu#L23) | 4.0553 | +0.14% / +0.32% | 未稳定加速 |
| [s01_permute](s01_permute.md) | [s00a_store](s00a_store.md) | [B 共享列置换与逆映射](../humming/experiments/s01_permute.cu#L150) | 4.0534 | -0.22% / +0.05% | 未稳定加速 |
| [s02_stream](s02_stream.md) | [s01_permute](s01_permute.md) | [尾波 Stream-K 及必要的部分和归约](../humming/experiments/s02_stream.cu#L72) | 3.9328 | +2.98% / +2.98% | 稳定加速 |
| [s03_raster](s03_raster.md) | [s02_stream](s02_stream.md) | [M 方向分组改为 8](../humming/experiments/s03_raster.cu#L97) | 3.9368 | -0.09% / -0.12% | 未稳定加速 |
| [s04_wait](s04_wait.md) | [s03_raster](s03_raster.md) | [拆开 WGMMA 发射和等待](../humming/experiments/s04_wait.cu#L74) | 3.9248 | +0.30% / +0.32% | 稳定加速 |
| [x01_plain_a](x01_plain_a.md) | [h12_stream](h12_stream.md) | [消融 A 的 64 B swizzle，TMA 和 WGMMA 同步改为线性 K8 平面](../humming/experiments/x01_plain_a.cu#L23) | 4.0869 | -3.21% / -3.21% | 未稳定加速 |
| [x02_plain_c](x02_plain_c.md) | [h12_stream](h12_stream.md) | [消融 C 的 128 B swizzle，写入坐标和 TMA 描述符同时调整](../humming/experiments/x02_plain_c.cu#L141) | 3.9745 | -0.35% / -0.41% | 未稳定加速 |
| [x03_early_scale](x03_early_scale.md) | [h12_stream](h12_stream.md) | [把通道尺度的实际载入移到分片首轮，保留原有 L2 预取](../humming/experiments/x03_early_scale.cu#L265) | 3.9592 | +0.03% / -0.01% | 未稳定加速 |
| [x04_grid78](x04_grid78.md) | [h11_raster](h11_raster.md) | [整块调度只启动 78 个常驻 CTA，保持编译时资源约束](../humming/experiments/x04_grid78.cu#L18) | 6.7789 | -63.35% / -63.50% | 未稳定加速 |
| [x05_bounds](x05_bounds.md) | [h08_tma_c](h08_tma_c.md) | [移除每 SM 至少两个 CTA 的编译提示，保持 156 个 CTA](../humming/experiments/x05_bounds.cu#L125) | 4.1618 | -0.28% / +0.06% | 未稳定加速 |
