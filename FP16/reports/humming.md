# Humming · FP16 单项实验

**主线只读 m00 → m08。** 每一步都从上一行派生。对照和 [原版还原实验](experiments.md) 独立保留。

区间判断采用两轮随机输入节时的算术平均值，含 ±0.5% 边界。稳定加速另按两组输入的 A/A 噪声判定。三级流水和常驻网格的保留证据见[主线说明](../humming/README.md)。

## 性能主线

[结论和方法](../README.md) · [指标口径](metrics.md)

点击版本看父子两轮数据、反汇编和下一步。正数表示节时。两组输入各两轮都超过 A/A 噪声才标稳定加速。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 平均节时 | 去向 | 判定 |
|---|---|---|---:|---:|---|---|---|
| [m00_base](m00_base.md) | — | [MMA，连续 N×K 权重，独立写回缓存](../humming/mainline/m00_base.cu#L153) | 6.0928 | — | — | 主线 | 起点 |
| [m01_flat](m01_flat.md) | [m00_base](m00_base.md) | [B 改排为 K/8×N×8，匹配读取坐标](../humming/mainline/m01_flat.cu#L42) | 6.0394 | +0.88% / +0.82% | +0.849% | 主线 | 稳定加速 |
| [m02_ring](m02_ring.md) | [m01_flat](m01_flat.md) | [K32 流水从两级改为三级](../humming/mainline/m02_ring.cu#L103) | 6.0416 | +0.01% / -0.08% | -0.031% | 三级依赖 | 未稳定加速 |
| [m03_unroll](m03_unroll.md) | [m02_ring](m02_ring.md) | [展开消费端三级循环](../humming/mainline/m03_unroll.cu#L105) | 5.9357 | +1.67% / +1.82% | +1.744% | 主线 | 稳定加速 |
| [m04_persistent](m04_persistent.md) | [m03_unroll](m03_unroll.md) | [固定 156 个常驻 CTA 领取任务](../humming/mainline/m04_persistent.cu#L17) | 5.9637 | -0.47% / -0.41% | -0.439% | WGMMA 协同 | 未稳定加速 |
| [m05_cta](m05_cta.md) | [m04_persistent](m04_persistent.md) | [CTA 从 128×128 改为 64×256](../humming/mainline/m05_cta.cu#L17) | 6.1065 | -2.34% / -2.84% | -2.588% | 分块依赖 | 未稳定加速 |
| [m06_warp](m06_warp.md) | [m05_cta](m05_cta.md) | [Warp N 从 32 扩到 64，匹配线程数](../humming/mainline/m06_warp.cu#L17) | 6.0151 | +1.53% / +1.82% | +1.673% | 主线 | 稳定加速 |
| [m07_ss](m07_ss.md) | [m06_warp](m06_warp.md) | [MMA 切换到 WGMMA SS，保持 B 的线性列序](../humming/mainline/m07_ss.cu#L292) | 4.0610 | +32.45% / +32.51% | +32.479% | 主线 | 稳定加速 |
| [m08_stream](m08_stream.md) | [m07_ss](m07_ss.md) | [尾波分 K，使用 half2 原子累加并复位锁](../humming/mainline/m08_stream.cu#L207) | 3.9684 | +2.13% / +2.42% | +2.274% | 主线 | 稳定加速 |

## 独立消融实验

以下对照仅从指定父版分出，不参与后续主线。

| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 平均节时 | 去向 | 判定 |
|---|---|---|---:|---:|---|---|---|
| [c01_no_grid](c01_no_grid.md) | [m07_ss](m07_ss.md) | [每块一个 CTA，关闭常驻网格](../humming/controls/c01_no_grid.cu#L17) | 4.1790 | -2.88% / -3.19% | -3.039% | 对照 | 未稳定加速 |
| [c02_no_wide](c02_no_wide.md) | [m07_ss](m07_ss.md) | [WGMMA 的 warp N 改回 32](../humming/controls/c02_no_wide.cu#L17) | 4.0560 | +0.13% / +0.11% | +0.120% | 对照 | 未稳定加速 |
| [c03_square](c03_square.md) | [c02_no_wide](c02_no_wide.md) | [WGMMA 采用 128×128，保留 warp N32](../humming/controls/c03_square.cu#L17) | 4.0534 | +0.37% / +0.03% | +0.203% | 对照 | 未稳定加速 |
| [c04_reuse](c04_reuse.md) | [m08_stream](m08_stream.md) | [终点单独打开共享内存复用](../humming/controls/c04_reuse.cu#L138) | 3.9594 | +0.53% / +0.02% | +0.274% | 对照 | 未稳定加速 |
| [c05_no_flat](c05_no_flat.md) | [m08_stream](m08_stream.md) | [终点改回连续 N×K 权重](../humming/controls/c05_no_flat.cu#L42) | 4.5599 | -14.81% / -14.97% | -14.893% | 对照 | 未稳定加速 |
| [c06_no_unroll](c06_no_unroll.md) | [m08_stream](m08_stream.md) | [终点关闭消费端展开](../humming/controls/c06_no_unroll.cu#L111) | 4.0254 | -1.28% / -1.58% | -1.434% | 对照 | 未稳定加速 |
| [c07_advance](c07_advance.md) | [m08_stream](m08_stream.md) | [终点只改用 B 指针步进](../humming/controls/c07_advance.cu#L21) | 3.9597 | +0.04% / +0.06% | +0.049% | 对照 | 未稳定加速 |
| [c08_permute](c08_permute.md) | [m08_stream](m08_stream.md) | [终点只开启 B 列置换与对应逆映射](../humming/controls/c08_permute.cu#L43) | 3.9575 | +0.45% / +0.09% | +0.266% | 对照 | 未稳定加速 |
| [c09_raster](c09_raster.md) | [m08_stream](m08_stream.md) | [终点只开启 M 方向分组 36](../humming/controls/c09_raster.cu#L131) | 3.9610 | +0.53% / -0.03% | +0.249% | 对照 | 未稳定加速 |
