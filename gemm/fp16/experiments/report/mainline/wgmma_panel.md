# wgmma_panel / 重选实测

[报告](../../../mainline/report/wgmma_panel.md) / [源码](../../../mainline/wgmma_panel.cu) / [双序批均值与计数](../reselection/measurements.json)

NCU `ncuB/wgmma_panel.ncu-rep`, KDA 118/123. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` 为 1024 FLOP/SM/周期.

当前 .cu SHA-256 `4209ef1272fa86901b6a44c747f93dabceaadbb3251d362eb3638b04c593de04`, 提取前源码 SHA-256 `3983fb027226fba9095af37a98eba4e2dee6251fe58e53b2c48d27ac0e0fb59d`, 目标指令 SHA-256 `b4ee98746cd2d96fc782a29fcebcea76f02691972a2e13ec46f6d5f79f98121a`. HGMMA ×8、LDGDEPBAR ×4、LDGSTS ×16、STG ×32.

### next_a -> wgmma_panel

两轮过线. 配对加速比 1.4377x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| combo | uniform | 6010.101 / 4180.427 | 6009.365 / 4179.851 | +30.44332% / +30.44438% | +30.44385% | 0.00782% | 1.00000% |
| combo | integer | 6009.280 / 4169.014 | 6008.864 / 4168.821 | +30.62374% / +30.62214% | +30.62294% | 0.00479% | - |
| fresh | uniform | 6008.853 / 4176.128 | 6009.195 / 4175.829 | +30.50041% / +30.50934% | +30.50488% | 0.05850% | 1.00000% |
| fresh | integer | 6008.736 / 4166.688 | 6008.256 / 4166.315 | +30.65616% / +30.65683% | +30.65650% | 0.00842% | - |

[初测与复测方法、所有候选及消融](../reselection/README.md)
