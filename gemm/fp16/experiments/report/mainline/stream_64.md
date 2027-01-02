# stream_64 / 重选实测

[报告](../../../mainline/report/stream_64.md) / [源码](../../../mainline/stream_64.cu) / [双序批均值与计数](../reselection/measurements.json)

NCU `ncuF/stream_64.ncu-rep`, KDA 118/123. `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.peak_sustained` 为 1024 FLOP/SM/周期.

当前 .cu SHA-256 `97e2e75ab4de10121505d387531a4aacd3e164523e194a4df762d67fab42f0b6`, 提取前源码 SHA-256 `d1fb6df216e35faf76e355ebe4eecaabbb6e0729306b91edc17be40ef31a27c7`, 目标指令 SHA-256 `2b29836b08b97d944c4d0d1600408e92dcb259723a092e930b86402661654059`. ATOMG ×1、HGMMA ×8、LDG ×96、LDGDEPBAR ×4、LDGSTS ×16、STG ×65.

### grid_312 -> stream_64

两轮过线. 配对加速比 1.0271x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| limits | uniform | 4020.352 / 3900.587 | 3974.464 / 3883.446 | +2.97897% / +2.29007% | +2.63452% | 0.02524% | 1.00000% |
| limits | integer | 4003.829 / 3868.811 | 3958.965 / 3869.237 | +3.37222% / +2.26645% | +2.81934% | 0.36777% | - |
| limits2 | uniform | 4000.800 / 3911.008 | 4001.344 / 3909.045 | +2.24435% / +2.30670% | +2.27553% | 0.04772% | 1.00000% |
| limits2 | integer | 3991.115 / 3899.957 | 3991.243 / 3900.843 | +2.28402% / +2.26496% | +2.27449% | 0.22784% | - |

[初测与复测方法、所有候选及消融](../reselection/README.md)
