# 18_flat_b / 单文件复测

[报告](../intermediate/18_flat_b.md) / [源码](../../src/intermediate/18_flat_b.cu)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_18_flat_b`, 采集 ID `m01_flat`, 计时 `cp`, NCU `ncu0/m01_flat.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.peak_sustained` = 682.667 FLOP/SM/周期.

目标函数静态 SASS 为 HMMA ×32、LDGDEPBAR ×3、LDGSTS ×9、LDSM ×24、STG ×8.

- 提取前源码 SHA-256 `e2e5d85366c61ad6d308e624dc9dbdd322dff2521adf4211678d514ec36fc264`
- 当前 .cu SHA-256 `8cae4e8c4f01862b22f73b395382acfee369fcb7ea0b07d3669e7cc36e2223ab`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `cb5c597d85c28c9bd6c10fa7190fbb6773af95af5ff861c9e20283096d9d2fb2`
- 提取前后目标指令编码 SHA-256 均为 `58106b210e4362f188bedb0baf83ab14a29cf7581bcd62a75cb2c657879f916f`
- 改写前模板版目标指令编码 SHA-256 `97af8e7daa70f49ea81aa38c12964491212faf748b51e5bf6c07cc675934784e`

### mma_prepacked -> 18_flat_b

初测通过, 未独立复测. 配对加速比 1.0741x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 7095.701 / 6598.282 | 7079.072 / 6598.411 | +7.01015% / +6.78989% | +6.90002% | 0.08075% | 1.00000% |
| cp | integer | 7070.198 / 6596.480 | 7074.091 / 6594.528 | +6.70021% / +6.77915% | +6.73968% | 0.00830% | - |

### 18_flat_b -> 19_three_stages

初测通过, 未独立复测. 配对加速比 1.0928x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 6598.282 / 6037.472 | 6598.411 / 6038.378 | +8.49933% / +8.48739% | +8.49336% | 0.00581% | 1.00000% |
| cp | integer | 6596.480 / 6034.933 | 6594.528 / 6035.413 | +8.51283% / +8.47847% | +8.49565% | 0.00388% | - |

[原始筛选与复测](validation.md)仅对应改写前的模板版. 完整历史报告和代码见单文件采样说明中的 before 目录.
