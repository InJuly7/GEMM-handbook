# W4A8 整核拆分与实测

[按原版还原](#按原版策略逐项还原) · [性能主线](#重新派生的性能主线) · [顺序实验](#优化顺序与未入选后继) · [反向实验](#反向实验)

[方法与复现](../README.md) · [上游策略核对](../coverage.md) · [解码专项](index.md)

**还原 28 版，10.4947 → 2.0706 ms，5.07×。** 上游 2.0718 ms。筛选后的性能主线共 10 版，终点 [p09_unroll](route/p09_unroll.md) 为 2.0570 ms。整核实验 mixed 中位数最低的是 [s15_unroll](route/s15_unroll.md)，2.0381 ms。

H20-3e，4096 × 8192 × 8192。每行点击版本看报告、点击变化看源码。正数表示节时，负数表示回退。每轮按直接父版算 1 − 子版中位数 / 父版中位数，正逆两个带符号结果取算术平均。独立耗时取 14 个批均值的中位数。

性能主线单独重排、编译和测试，直接入选要超过 +0.5% 且在 unit 和 mixed 各两轮均超过 A/A 噪声。三级流水是 WGMMA 硬依赖，生产组的例外见 [p07 反向复测](route/p07_ws.md#固定后继的反向复测)。原版还原保留全部版本，反向实验的收益方向是关闭或替换该机制后相对父版的节时。

## 按原版策略逐项还原

| 版本与报告 | 直接父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正 / 逆 | 平均节时 | 收益 | 四轮过噪声 | 去向 |
|---|---|---|---:|---:|---:|---|---:|---|---|---|
| [s00_mma](route/s00_mma.md) | — | [warp MMA FP8，标量解码，同步搬运](../../W4A8/steps/s00_mma.cu) | 10458.65 | 10494.65 | 52.38 | — | — | — | — | 共同起点 |
| [s00a_async](route/s00a_async.md) | [s00_mma](route/s00_mma.md) | [cp.async 及提交与完成等待](../../W4A8/steps/s00a_async.cu) | 10514.52 | 10553.70 | 52.09 | -0.5210% / -0.5846% | -0.5528% | 回退 | 否 | 还原实验 |
| [s01_bits](route/s01_bits.md) | [s00a_async](route/s00a_async.md) | [直接构造 E4M3 字节](../../W4A8/steps/s01_bits.cu) | 10798.80 | 10796.04 | 50.92 | -2.3538% / -2.2525% | -2.3031% | 回退 | 否 | 还原实验 |
| [s02_table](route/s02_table.md) | [s01_bits](route/s01_bits.md) | [按尺度复用幅值表](../../W4A8/steps/s02_table.cu) | 7817.62 | 7813.93 | 70.36 | +27.6231% / +27.5728% | +27.5979% | 稳定加速 | 是 | 还原实验 |
| [s03_prmt](route/s03_prmt.md) | [s02_table](route/s02_table.md) | [PRMT 四路选字节](../../W4A8/steps/s03_prmt.cu) | 7075.32 | 7077.97 | 77.67 | +9.4160% / +9.4861% | +9.4510% | 稳定加速 | 是 | 还原实验 |
| [s04_grid](route/s04_grid.md) | [s03_prmt](route/s03_prmt.md) | [常驻 78 CTA](../../W4A8/steps/s04_grid.cu) | 7076.44 | 7079.79 | 77.65 | -0.0240% / -0.0319% | -0.0279% | ±0.5% 内 | 否 | 还原实验 |
| [s05_stage3](route/s05_stage3.md) | [s04_grid](route/s04_grid.md) | [K 流水 2 → 3](../../W4A8/steps/s05_stage3.cu) | 6924.92 | 6930.04 | 79.33 | +2.1114% / +2.2700% | +2.1907% | 稳定加速 | 是 | 还原实验 |
| [s06_wgmma](route/s06_wgmma.md) | [s05_stage3](route/s05_stage3.md) | [跨 warp WGMMA RS 操作数协议](../../W4A8/steps/s06_wgmma.cu) | 2288.15 | 2294.22 | 239.63 | +66.8958% / +66.8384% | +66.8671% | 稳定加速 | 是 | 还原实验 |
| [s07_bar](route/s07_bar.md) | [s06_wgmma](route/s06_wgmma.md) | [mbarrier 流水](../../W4A8/steps/s07_bar.cu) | 2606.25 | 2613.17 | 210.38 | -13.9514% / -13.8441% | -13.8978% | 回退 | 否 | 还原实验 |
| [s08_a](route/s08_a.md) | [s07_bar](route/s07_bar.md) | [A 走 TMA](../../W4A8/steps/s08_a.cu) | 2703.75 | 2707.36 | 203.06 | -3.5506% / -3.6629% | -3.6067% | 回退 | 否 | 还原实验 |
| [s09_b](route/s09_b.md) | [s08_a](route/s08_a.md) | [B 走 TMA](../../W4A8/steps/s09_b.cu) | 2558.35 | 2563.34 | 214.47 | +5.2740% / +5.3423% | +5.3082% | 稳定加速 | 是 | 还原实验 |
| [s10_bs](route/s10_bs.md) | [s09_b](route/s09_b.md) | [分组尺度走 TMA](../../W4A8/steps/s10_bs.cu) | 2529.10 | 2535.94 | 216.79 | +1.1323% / +1.0420% | +1.0872% | 稳定加速 | 是 | 还原实验 |
| [s11_c](route/s11_c.md) | [s10_bs](route/s10_bs.md) | [C 走 TMA](../../W4A8/steps/s11_c.cu) | 2534.41 | 2540.71 | 216.38 | -0.2175% / -0.1640% | -0.1908% | ±0.5% 内 | 否 | 还原实验 |
| [s12_stage4](route/s12_stage4.md) | [s11_c](route/s11_c.md) | [K 流水 3 → 4](../../W4A8/steps/s12_stage4.cu) | 2563.96 | 2571.44 | 213.79 | -1.5096% / -1.2045% | -1.3571% | 回退 | 否 | 还原实验 |
| [s13_ws](route/s13_ws.md) | [s12_stage4](route/s12_stage4.md) | [独立生产者 warpgroup](../../W4A8/steps/s13_ws.cu) | 2104.68 | 2110.59 | 260.47 | +18.1801% / +17.6551% | +17.9176% | 稳定加速 | 是 | 还原实验 |
| [s13a_ring](route/s13a_ring.md) | [s13_ws](route/s13_ws.md) | [跨 tile 连续环形缓冲](../../W4A8/steps/s13a_ring.cu) | 2062.57 | 2069.02 | 265.71 | +1.9556% / +2.2782% | +2.1169% | 稳定加速 | 是 | 还原实验 |
| [s13b_overlap](route/s13b_overlap.md) | [s13a_ring](route/s13a_ring.md) | [提前释放尾处理握手](../../W4A8/steps/s13b_overlap.cu) | 2056.27 | 2062.92 | 266.49 | +0.2506% / +0.3346% | +0.2926% | ±0.5% 内 | 否 | 还原实验 |
| [s13c_drain](route/s13c_drain.md) | [s13b_overlap](route/s13b_overlap.md) | [C 的 TMA 等待下沉至复用前](../../W4A8/steps/s13c_drain.cu) | 2057.32 | 2062.82 | 266.51 | +0.0424% / -0.0202% | +0.0111% | ±0.5% 内 | 否 | 还原实验 |
| [s13d_pa](route/s13d_pa.md) | [s13c_drain](route/s13c_drain.md) | [预取 A](../../W4A8/steps/s13d_pa.cu) | 2055.76 | 2062.00 | 266.61 | -0.0858% / +0.0269% | -0.0295% | ±0.5% 内 | 否 | 还原实验 |
| [s13e_pb](route/s13e_pb.md) | [s13d_pa](route/s13d_pa.md) | [预取 B](../../W4A8/steps/s13e_pb.cu) | 2056.27 | 2061.25 | 266.71 | +0.0976% / +0.0879% | +0.0928% | ±0.5% 内 | 否 | 还原实验 |
| [s13f_ps](route/s13f_ps.md) | [s13e_pb](route/s13e_pb.md) | [预取分组尺度](../../W4A8/steps/s13f_ps.cu) | 2052.35 | 2058.47 | 267.07 | +0.2224% / +0.0626% | +0.1425% | ±0.5% 内 | 否 | 还原实验 |
| [s14_regs](route/s14_regs.md) | [s13f_ps](route/s13f_ps.md) | [寄存器重分配](../../W4A8/steps/s14_regs.cu) | 2054.94 | 2060.20 | 266.85 | -0.1550% / +0.0155% | -0.0697% | ±0.5% 内 | 否 | 还原实验 |
| [s15_unroll](route/s15_unroll.md) | [s14_regs](route/s14_regs.md) | [消费循环展开 4](../../W4A8/steps/s15_unroll.cu) | 2032.12 | 2038.07 | 269.74 | +1.1441% / +0.9881% | +1.0661% | 稳定加速 | 是 | 还原实验 |
| [s16_m88](route/s16_m88.md) | [s15_unroll](route/s15_unroll.md) | [CTA M 64 → 88](../../W4A8/steps/s16_m88.cu) | 2069.97 | 2073.40 | 265.15 | -1.7452% / -1.7322% | -1.7387% | 回退 | 否 | 还原实验 |
| [s17_wait](route/s17_wait.md) | [s16_m88](route/s16_m88.md) | [分离发射和等待](../../W4A8/steps/s17_wait.cu) | 2065.14 | 2070.85 | 265.47 | +0.1147% / +0.1312% | +0.1229% | ±0.5% 内 | 是 | 还原实验 |
| [s18_dp](route/s18_dp.md) | [s17_wait](route/s17_wait.md) | [DP4A 取尺度](../../W4A8/steps/s18_dp.cu) | 2066.61 | 2072.26 | 265.29 | -0.0896% / -0.0541% | -0.0719% | ±0.5% 内 | 否 | 还原实验 |
| [s19_ptx](route/s19_ptx.md) | [s18_dp](route/s18_dp.md) | [显式 PTX 字节选择](../../W4A8/steps/s19_ptx.cu) | 2066.25 | 2072.10 | 265.31 | +0.0453% / -0.0566% | -0.0057% | ±0.5% 内 | 否 | 还原实验 |
| [s20_lop](route/s20_lop.md) | [s19_ptx](route/s19_ptx.md) | [显式 LOP3 合入符号](../../W4A8/steps/s20_lop.cu) | 2065.07 | 2070.64 | 265.50 | +0.0530% / +0.1183% | +0.0857% | ±0.5% 内 | 否 | 还原终点 |
| [original](route/original.md) | — | [原版参照](../../W4A8/reference/original.cu) | 2066.61 | 2071.78 | 265.35 | — | — | — | — | 上游参照 |

## 重新派生的性能主线

| 版本与报告 | 直接父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正 / 逆 | 平均节时 | 收益 | 四轮过噪声 | 去向 |
|---|---|---|---:|---:|---:|---|---:|---|---|---|
| [s00_mma](route/s00_mma.md) | — | [warp MMA FP8，标量解码，同步搬运](../../W4A8/steps/s00_mma.cu) | 10458.65 | 10494.65 | 52.38 | — | — | — | — | 共同起点 |
| [p01_depth](route/p01_depth.md) | [s00_mma](route/s00_mma.md) | [流水三级，满足 WGMMA 最低深度](../../W4A8/performance/p01_depth.cu) | 11523.95 | 11584.61 | 47.46 | -10.3930% / -10.3719% | -10.3824% | 回退 | 否 | WGMMA 硬依赖 |
| [p02_wgmma](route/p02_wgmma.md) | [p01_depth](route/p01_depth.md) | [WGMMA RS 替换 warp MMA](../../W4A8/performance/p02_wgmma.cu) | 6718.56 | 6758.24 | 81.35 | +41.6618% / +41.6621% | +41.6619% | 稳定加速 | 是 | 性能主线 |
| [p03_async](route/p03_async.md) | [p02_wgmma](route/p02_wgmma.md) | [异步拷贝及提交与等待](../../W4A8/performance/p03_async.cu) | 5797.96 | 5827.55 | 94.34 | +13.7924% / +13.7499% | +13.7712% | 稳定加速 | 是 | 性能主线 |
| [p04_bits](route/p04_bits.md) | [p03_async](route/p03_async.md) | [直接构造 E4M3 字节](../../W4A8/performance/p04_bits.cu) | 5109.26 | 5118.98 | 107.40 | +12.0967% / +12.2275% | +12.1621% | 稳定加速 | 是 | 性能主线 |
| [p05_table](route/p05_table.md) | [p04_bits](route/p04_bits.md) | [复用幅值表](../../W4A8/performance/p05_table.cu) | 3786.36 | 3790.82 | 145.02 | +25.9656% / +25.9207% | +25.9432% | 稳定加速 | 是 | 性能主线 |
| [p06_prmt](route/p06_prmt.md) | [p05_table](route/p05_table.md) | [四路 PRMT 选择](../../W4A8/performance/p06_prmt.cu) | 2084.56 | 2090.52 | 262.98 | +44.8592% / +44.8472% | +44.8532% | 稳定加速 | 是 | 性能主线 |
| [p07_ws](route/p07_ws.md) | [p06_prmt](route/p06_prmt.md) | [独立生产者和消费组，使用必要的 mbarrier](../../W4A8/performance/p07_ws.cu) | 2146.53 | 2152.27 | 255.43 | -2.9492% / -2.9619% | -2.9556% | 回退 | 否 | 协同保留 |
| [p08_grid](route/p08_grid.md) | [p07_ws](route/p07_ws.md) | [每 SM 常驻一个 CTA](../../W4A8/performance/p08_grid.cu) | 2106.55 | 2105.38 | 261.12 | +2.1153% / +2.3158% | +2.2155% | 稳定加速 | 是 | 性能主线 |
| [p09_unroll](route/p09_unroll.md) | [p08_grid](route/p08_grid.md) | [消费者展开三级](../../W4A8/performance/p09_unroll.cu) | 2052.66 | 2056.97 | 267.26 | +2.3469% / +2.1703% | +2.2586% | 稳定加速 | 是 | 性能主线 |

## 优化顺序与未入选后继

| 版本与报告 | 直接父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正 / 逆 | 平均节时 | 收益 | 四轮过噪声 | 去向 |
|---|---|---|---:|---:|---:|---|---:|---|---|---|
| [p10_ring](route/p10_ring.md) | [p09_unroll](route/p09_unroll.md) | [跨 tile 连续流水](../../W4A8/performance/p10_ring.cu) | 2044.22 | 2054.31 | 267.61 | +0.3204% / -0.0840% | +0.1182% | ±0.5% 内 | 否 | 顺序实验 |
| [p11_b](route/p11_b.md) | [p10_ring](route/p10_ring.md) | [B 走 TMA](../../W4A8/performance/p11_b.cu) | 2043.84 | 2055.27 | 267.49 | +0.0317% / -0.0513% | -0.0098% | ±0.5% 内 | 否 | 顺序实验 |
| [p12_bs](route/p12_bs.md) | [p11_b](route/p11_b.md) | [尺度走 TMA](../../W4A8/performance/p12_bs.cu) | 2043.46 | 2049.91 | 268.18 | -0.0291% / +0.4816% | +0.2262% | ±0.5% 内 | 否 | 顺序实验 |
| [p13_a](route/p13_a.md) | [p12_bs](route/p12_bs.md) | [A 走 TMA](../../W4A8/performance/p13_a.cu) | 2042.93 | 2049.59 | 268.23 | +0.0458% / +0.0125% | +0.0291% | ±0.5% 内 | 否 | 顺序实验 |
| [p14_c](route/p14_c.md) | [p13_a](route/p13_a.md) | [C 走 TMA](../../W4A8/performance/p14_c.cu) | 2042.76 | 2048.87 | 268.32 | +0.0286% / +0.0406% | +0.0346% | ±0.5% 内 | 否 | 顺序实验 |
| [q07_unroll](route/q07_unroll.md) | [p06_prmt](route/p06_prmt.md) | [消费循环展开三级](../../W4A8/performance/q07_unroll.cu) | 2086.26 | 2092.65 | 262.71 | -0.1041% / -0.1000% | -0.1020% | ±0.5% 内 | 否 | 顺序实验 |
| [q08_wait](route/q08_wait.md) | [q07_unroll](route/q07_unroll.md) | [分离发射和等待](../../W4A8/performance/q08_wait.cu) | 2084.04 | 2090.50 | 262.98 | +0.1055% / +0.0999% | +0.1027% | ±0.5% 内 | 否 | 顺序实验 |
| [q09_wait](route/q09_wait.md) | [p06_prmt](route/p06_prmt.md) | [分离发射和等待](../../W4A8/performance/q09_wait.cu) | 2084.81 | 2090.84 | 262.94 | -0.0036% / -0.0270% | -0.0153% | ±0.5% 内 | 否 | 顺序实验 |
| [q10_ws](route/q10_ws.md) | [q07_unroll](route/q07_unroll.md) | [在已展开的消费循环上拆生产组](../../W4A8/performance/q10_ws.cu) | 2071.38 | 2077.37 | 264.64 | +0.7401% / +0.6886% | +0.7144% | 稳定加速 | 是 | 顺序实验 |
| [q11_grid](route/q11_grid.md) | [q07_unroll](route/q07_unroll.md) | [固定展开后切换为 78 CTA](../../W4A8/performance/q11_grid.cu) | 2238.65 | 2245.11 | 244.87 | -7.2945% / -7.2744% | -7.2844% | 回退 | 否 | 顺序实验 |

## 反向实验

| 版本与报告 | 直接父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正 / 逆 | 平均节时 | 收益 | 四轮过噪声 | 去向 |
|---|---|---|---:|---:|---:|---|---:|---|---|---|
| [a01_grid](route/a01_grid.md) | [s20_lop](route/s20_lop.md) | [每个输出 tile 单独启动一个 CTA](../../W4A8/ablations/a01_grid.cu) | 2087.89 | 2092.31 | 262.75 | -1.0441% / -1.0329% | -1.0385% | 回退 | 否 | 反向实验 |
| [a02_a](route/a02_a.md) | [s20_lop](route/s20_lop.md) | [A 改回 cp.async](../../W4A8/ablations/a02_a.cu) | 2069.17 | 2075.05 | 264.94 | -0.1890% / -0.2524% | -0.2207% | ±0.5% 内 | 否 | 反向实验 |
| [a03_b](route/a03_b.md) | [s20_lop](route/s20_lop.md) | [B 改回 cp.async](../../W4A8/ablations/a03_b.cu) | 2072.36 | 2078.34 | 264.52 | -0.3796% / -0.3343% | -0.3570% | ±0.5% 内 | 否 | 反向实验 |
| [a04_bs](route/a04_bs.md) | [s20_lop](route/s20_lop.md) | [分组尺度改回 cp.async](../../W4A8/ablations/a04_bs.cu) | 2063.69 | 2068.08 | 265.83 | +0.1303% / +0.1180% | +0.1241% | ±0.5% 内 | 是 | 反向实验 |
| [a05_c](route/a05_c.md) | [s20_lop](route/s20_lop.md) | [C 改回常规写回](../../W4A8/ablations/a05_c.cu) | 2065.37 | 2070.99 | 265.46 | -0.0124% / -0.0258% | -0.0191% | ±0.5% 内 | 否 | 反向实验 |
| [a06_stage](route/a06_stage.md) | [s20_lop](route/s20_lop.md) | [四级缩到三级](../../W4A8/ablations/a06_stage.cu) | 2067.82 | 2073.71 | 265.11 | -0.1556% / -0.1257% | -0.1406% | ±0.5% 内 | 否 | 反向实验 |
| [a07_regs](route/a07_regs.md) | [s20_lop](route/s20_lop.md) | [取消不对称寄存器配额](../../W4A8/ablations/a07_regs.cu) | 2063.70 | 2070.50 | 265.52 | -0.0155% / +0.0350% | +0.0098% | ±0.5% 内 | 否 | 反向实验 |
| [a08_ring](route/a08_ring.md) | [s20_lop](route/s20_lop.md) | [各 tile 独立启动环形缓冲](../../W4A8/ablations/a08_ring.cu) | 2063.74 | 2069.96 | 265.59 | +0.0345% / +0.0345% | +0.0345% | ±0.5% 内 | 是 | 反向实验 |
| [a09_prod](route/a09_prod.md) | [s20_lop](route/s20_lop.md) | [生产者采用运行期 K 次数](../../W4A8/ablations/a09_prod.cu) | 2066.70 | 2070.20 | 265.56 | +0.0222% / +0.0237% | +0.0229% | ±0.5% 内 | 否 | 反向实验 |
| [a10_cons](route/a10_cons.md) | [s20_lop](route/s20_lop.md) | [消费者采用运行期 K 次数](../../W4A8/ablations/a10_cons.cu) | 2065.72 | 2071.01 | 265.45 | -0.0386% / +0.0366% | -0.0010% | ±0.5% 内 | 否 | 反向实验 |
| [a11_addr](route/a11_addr.md) | [s20_lop](route/s20_lop.md) | [逐次求 B 片段起始地址](../../W4A8/ablations/a11_addr.cu) | 2066.04 | 2072.04 | 265.32 | -0.0737% / -0.0139% | -0.0438% | ±0.5% 内 | 否 | 反向实验 |
| [a12_bvec](route/a12_bvec.md) | [s20_lop](route/s20_lop.md) | [B 寄存器载入改为 32 位](../../W4A8/ablations/a12_bvec.cu) | 2065.86 | 2075.95 | 264.82 | -0.4528% / -0.0417% | -0.2473% | ±0.5% 内 | 否 | 反向实验 |
| [a13_bsvec](route/a13_bsvec.md) | [s20_lop](route/s20_lop.md) | [尺度改为逐字节读取](../../W4A8/ablations/a13_bsvec.cu) | 2065.43 | 2070.45 | 265.53 | +0.0098% / +0.0216% | +0.0157% | ±0.5% 内 | 否 | 反向实验 |
| [a14_bslayout](route/a14_bslayout.md) | [a13_bsvec](route/a13_bsvec.md) | [取消尺度的 N 维预排](../../W4A8/ablations/a14_bslayout.cu) | 2068.49 | 2073.42 | 265.14 | -0.1272% / -0.1690% | -0.1481% | ±0.5% 内 | 否 | 反向实验 |
| [a15_sign](route/a15_sign.md) | [s20_lop](route/s20_lop.md) | [权重按 mode 0，符号位交错移到主循环](../../W4A8/ablations/a15_sign.cu) | 2065.81 | 2075.64 | 264.86 | -0.0113% / -0.4801% | -0.2457% | ±0.5% 内 | 否 | 反向实验 |
| [a16_cxor](route/a16_cxor.md) | [s20_lop](route/s20_lop.md) | [取消 C 的 XOR 及对应 TMA swizzle](../../W4A8/ablations/a16_cxor.cu) | 2077.85 | 2082.85 | 263.94 | -0.5826% / -0.6120% | -0.5973% | 回退 | 否 | 反向实验 |
| [a17_ctile](route/a17_ctile.md) | [s20_lop](route/s20_lop.md) | [C 整 CTA 写回](../../W4A8/ablations/a17_ctile.cu) | 2070.27 | 2075.96 | 264.82 | -0.2483% / -0.2638% | -0.2560% | ±0.5% 内 | 否 | 反向实验 |
| [a18_scale](route/a18_scale.md) | [s20_lop](route/s20_lop.md) | [将整张量尺度乘法移回每个元素](../../W4A8/ablations/a18_scale.cu) | 2067.50 | 2072.49 | 265.26 | -0.1226% / -0.0845% | -0.1035% | ±0.5% 内 | 否 | 反向实验 |
| [a19_half](route/a19_half.md) | [s20_lop](route/s20_lop.md) | [成对 FP16 落共享改为两个 16 位写](../../W4A8/ablations/a19_half.cu) | 2057.91 | 2063.89 | 266.37 | +0.3101% / +0.3518% | +0.3310% | ±0.5% 内 | 是 | 反向实验 |
| [a20_overlap](route/a20_overlap.md) | [s20_lop](route/s20_lop.md) | [推迟尾处理握手](../../W4A8/ablations/a20_overlap.cu) | 2071.88 | 2077.11 | 264.67 | -0.3039% / -0.3271% | -0.3155% | ±0.5% 内 | 否 | 反向实验 |
| [a21_unroll](route/a21_unroll.md) | [s20_lop](route/s20_lop.md) | [消费阶段循环不展开](../../W4A8/ablations/a21_unroll.cu) | 2070.19 | 2075.40 | 264.89 | -0.2163% / -0.2323% | -0.2243% | ±0.5% 内 | 否 | 反向实验 |
| [a22_wait](route/a22_wait.md) | [s20_lop](route/s20_lop.md) | [WGMMA 立即等待](../../W4A8/ablations/a22_wait.cu) | 2068.75 | 2073.08 | 265.19 | -0.0876% / -0.1370% | -0.1123% | ±0.5% 内 | 否 | 反向实验 |
| [a23_proll](route/a23_proll.md) | [s20_lop](route/s20_lop.md) | [生产者循环展开为四级](../../W4A8/ablations/a23_proll.cu) | 2065.75 | 2071.95 | 265.33 | -0.0721% / -0.0422% | -0.0572% | ±0.5% 内 | 否 | 反向实验 |
| [a24_as](route/a24_as.md) | [s20_lop](route/s20_lop.md) | [token 尺度同步载入](../../W4A8/ablations/a24_as.cu) | 2066.39 | 2071.45 | 265.40 | -0.0531% / -0.0196% | -0.0363% | ±0.5% 内 | 否 | 反向实验 |
| [a25_axor](route/a25_axor.md) | [s20_lop](route/s20_lop.md) | [A 采用 64 B 布局与匹配的 WGMMA 描述符](../../W4A8/ablations/a25_axor.cu) | 2066.82 | 2072.31 | 265.29 | -0.0752% / -0.0824% | -0.0788% | ±0.5% 内 | 否 | 反向实验 |
| [a26_c2d](route/a26_c2d.md) | [s20_lop](route/s20_lop.md) | [C 从三维整组写改为二维分段写](../../W4A8/ablations/a26_c2d.cu) | 2065.70 | 2070.80 | 265.48 | +0.0144% / -0.0412% | -0.0134% | ±0.5% 内 | 否 | 反向实验 |
| [a27_shuffle](route/a27_shuffle.md) | [s20_lop](route/s20_lop.md) | [跨 lane 转置用共享暂存代替 shuffle](../../W4A8/ablations/a27_shuffle.cu) | 2061.82 | 2067.16 | 265.95 | +0.1834% / +0.1638% | +0.1736% | ±0.5% 内 | 是 | 反向实验 |
| [a28_lateb](route/a28_lateb.md) | [s20_lop](route/s20_lop.md) | [B 寄存器载入移到 WGMMA 等待后](../../W4A8/ablations/a28_lateb.cu) | 2064.62 | 2068.95 | 265.72 | +0.0886% / +0.0634% | +0.0760% | ±0.5% 内 | 否 | 反向实验 |
| [a29_lates](route/a29_lates.md) | [s20_lop](route/s20_lop.md) | [尺度寄存器载入移到 WGMMA 等待后](../../W4A8/ablations/a29_lates.cu) | 2062.78 | 2068.14 | 265.82 | +0.1602% / +0.0974% | +0.1288% | ±0.5% 内 | 是 | 反向实验 |
| [a30_nk](route/a30_nk.md) | [a15_sign](route/a15_sign.md) | [取消 B 片段预排，直接读取原始 NK](../../W4A8/ablations/a30_nk.cu) | 2077.90 | 2080.13 | 264.29 | -0.4378% / +0.0210% | -0.2084% | ±0.5% 内 | 否 | 反向实验 |
| [a31_bsaddr](route/a31_bsaddr.md) | [s20_lop](route/s20_lop.md) | [逐次计算分组尺度地址](../../W4A8/ablations/a31_bsaddr.cu) | 2065.89 | 2072.14 | 265.31 | -0.0876% / -0.0680% | -0.0778% | ±0.5% 内 | 否 | 反向实验 |
| [a32_raster](route/a32_raster.md) | [s20_lop](route/s20_lop.md) | [M 方向每八块分组调度](../../W4A8/ablations/a32_raster.cu) | 2065.56 | 2071.23 | 265.43 | -0.0134% / -0.0562% | -0.0348% | ±0.5% 内 | 否 | 反向实验 |
| [a33_k64](route/a33_k64.md) | [s20_lop](route/s20_lop.md) | [K tile 缩至 64，保持 K32 片段](../../W4A8/ablations/a33_k64.cu) | 2069.37 | 2078.59 | 264.49 | -0.1916% / -0.5986% | -0.3951% | ±0.5% 内 | 否 | 反向实验 |
| [a34_n128](route/a34_n128.md) | [a17_ctile](route/a17_ctile.md) | [固定整 CTA 写回，N 缩至一个计算组](../../W4A8/ablations/a34_n128.cu) | 2067.24 | 2077.96 | 264.56 | -0.2903% / +0.1454% | -0.0725% | ±0.5% 内 | 否 | 反向实验 |
| [a35_asvec](route/a35_asvec.md) | [s20_lop](route/s20_lop.md) | [token 尺度从 128 位改为四次 32 位载入](../../W4A8/ablations/a35_asvec.cu) | 2062.89 | 2068.82 | 265.73 | +0.0871% / +0.0969% | +0.0920% | ±0.5% 内 | 是 | 反向实验 |
| [a36_convert](route/a36_convert.md) | [s20_lop](route/s20_lop.md) | [FP32 到 FP16 拆成两次转换](../../W4A8/ablations/a36_convert.cu) | 2065.50 | 2070.14 | 265.56 | +0.0510% / +0.0139% | +0.0325% | ±0.5% 内 | 否 | 反向实验 |
| [a37_reuse](route/a37_reuse.md) | [a08_ring](route/a08_ring.md) | [固定独立环，让输出复用最后一级共享缓冲](../../W4A8/ablations/a37_reuse.cu) | 2071.17 | 2076.87 | 264.70 | -0.2963% / -0.3700% | -0.3331% | ±0.5% 内 | 否 | 反向实验 |
| [a38_scalar](route/a38_scalar.md) | [a12_bvec](route/a12_bvec.md) | [内联 PTX 固定 B 的 32 位读取，阻止编译器重新合并](../../W4A8/ablations/a38_scalar.cu) | 2066.41 | 2072.10 | 265.31 | +0.3713% / -0.0283% | +0.1715% | ±0.5% 内 | 否 | 反向实验 |
| [a39_pa](route/a39_pa.md) | [s20_lop](route/s20_lop.md) | [只关闭 A 的 TMA 预取](../../W4A8/ablations/a39_pa.cu) | 2065.94 | 2072.23 | 265.30 | -0.0912% / -0.0340% | -0.0626% | ±0.5% 内 | 否 | 反向实验 |
| [a40_pb](route/a40_pb.md) | [s20_lop](route/s20_lop.md) | [只关闭 B 的 TMA 预取](../../W4A8/ablations/a40_pb.cu) | 2065.75 | 2070.73 | 265.49 | +0.0000% / -0.0046% | -0.0023% | ±0.5% 内 | 否 | 反向实验 |
| [a41_ps](route/a41_ps.md) | [s20_lop](route/s20_lop.md) | [只关闭 BS 的 TMA 预取](../../W4A8/ablations/a41_ps.cu) | 2065.45 | 2070.99 | 265.46 | -0.0072% / -0.0175% | -0.0124% | ±0.5% 内 | 否 | 反向实验 |
| [a42_volatile](route/a42_volatile.md) | [a38_scalar](route/a38_scalar.md) | [给共享读添加 PTX volatile 限制以固定宽度](../../W4A8/ablations/a42_volatile.cu) | 2066.79 | 2071.86 | 265.34 | +0.0504% / -0.0031% | +0.0237% | ±0.5% 内 | 否 | 反向实验 |

## 指标定义

PC 占比以 PC 总样本为分母。静态指令数仅统计目标函数，包含所有基本块。
- Tensor 活跃 %　`sm__pipe_tensor_type_hmma_hgmma_qgmma_imma_igmma_bmma_bgmma_cycles_active.avg.pct_of_peak_sustained_elapsed`
- ALU 活跃 %　`sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed`
- 动态 warp 指令 M　`smsp__inst_executed.sum`
- 寄存器/线程　`launch__registers_per_thread`
- 活跃 warp %　`sm__warps_active.avg.pct_of_peak_sustained_active`
- TMA 读　`smsp__sass_inst_executed_op_tma_ld.sum`
- TMA 写　`smsp__sass_inst_executed_op_tma_st.sum`
- DRAM 读 MiB　`dram__bytes_read.sum`
- DRAM 写 MiB　`dram__bytes_write.sum`
- L2 命中 %　`lts__t_sector_hit_rate.pct`
- 共享读冲突　`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`
- PC 样本　`smsp__pcsamp_sample_count`
- 数学管线阻塞 PC %　`smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`
- 短依赖 PC %　`smsp__pcsamp_warps_issue_stalled_short_scoreboard`
- 长依赖 PC %　`smsp__pcsamp_warps_issue_stalled_long_scoreboard`
- 共享写冲突　`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`
