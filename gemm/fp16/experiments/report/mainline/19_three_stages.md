# 19_three_stages / 单文件复测

[报告](../intermediate/19_three_stages.md) / [源码](../../src/intermediate/19_three_stages.cu)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_19_three_stages`, 采集 ID `m02_ring`, 计时 `cp`, NCU `ncu0/m02_ring.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.peak_sustained` = 682.667 FLOP/SM/周期.

目标函数静态 SASS 为 HMMA ×64、LDGDEPBAR ×5、LDGSTS ×13、LDSM ×40、STG ×8.

- 提取前源码 SHA-256 `b93c584c6dd705465d20de471dc03dfcdda76516a6144184d4a318a33889164e`
- 当前 .cu SHA-256 `50afed9e3eb4489ee37b44f3e152f5cd15af760bbfd63e8734a7fad14fc29e0d`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `229c7d9022e38daf1ba2b1e28148ca3649da83189da44bd2321b9a55f6564488`
- 提取前后目标指令编码 SHA-256 均为 `a5711bf851a240dc50f18723aac7397cf22166ec9fa760993b5c1a36a9bccf79`
- 改写前模板版目标指令编码 SHA-256 `3219f2c37025ea6b52feb8bb23f94a2ad66b40846597bfde8d90f20e2ffb7168`

### 18_flat_b -> 19_three_stages

初测通过, 未独立复测. 配对加速比 1.0928x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 6598.282 / 6037.472 | 6598.411 / 6038.378 | +8.49933% / +8.48739% | +8.49336% | 0.00581% | 1.00000% |
| cp | integer | 6596.480 / 6034.933 | 6594.528 / 6035.413 | +8.51283% / +8.47847% | +8.49565% | 0.00388% | - |

### 19_three_stages -> consumer_unroll

初测通过, 未独立复测. 配对加速比 1.0137x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 6037.472 / 5956.875 | 6038.378 / 5955.744 | +1.33495% / +1.36848% | +1.35171% | 0.01556% | 1.00000% |
| cp | integer | 6034.933 / 5953.131 | 6035.413 / 5952.854 | +1.35547% / +1.36791% | +1.36169% | 0.01631% | - |

[原始筛选与复测](validation.md)仅对应改写前的模板版. 完整历史报告和代码见单文件采样说明中的 before 目录.
