# grid_312 / 重选实测

[报告](../../../mainline/report/grid_312.md) / [源码](../../../mainline/grid_312.cu) / [双序批均值与计数](../reselection/measurements.json)

NCU `ncuC/grid_312.ncu-rep`, KDA 118/123. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` 为 1024 FLOP/SM/周期.

当前 .cu SHA-256 `8d03d73e32731c6337ccaf91ea7580b6dc9c43d4554ca18e365c3ed9e0f52993`, 提取前源码 SHA-256 `28afafcf08e050cb91fc3b1f87e5b389e1f11f4aacdd0b09b26b0c131f4c1936`, 目标指令 SHA-256 `bc8afb29d83923d3c2946c6c009a4e7c5a60443002ec99b9602d89bce49d3a90`. HGMMA ×8、LDGDEPBAR ×4、LDGSTS ×16、STG ×32.

### wgmma_panel -> grid_312

两轮过线. 配对加速比 1.0419x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| schedule | uniform | 4178.144 / 4009.845 | 4177.739 / 4009.728 | +4.02808% / +4.02158% | +4.02483% | 0.68293% | 1.36586% |
| schedule | integer | 4169.045 / 3996.480 | 4169.109 / 3996.128 | +4.13920% / +4.14911% | +4.14415% | 0.78450% | - |
| order | uniform | 4205.269 / 4017.568 | 4190.912 / 4015.968 | +4.46347% / +4.17437% | +4.31892% | 0.36877% | 1.00000% |
| order | integer | 4175.648 / 4002.122 | 4176.278 / 4002.027 | +4.15567% / +4.17240% | +4.16403% | 0.00254% | - |

[初测与复测方法、所有候选及消融](../reselection/README.md)
