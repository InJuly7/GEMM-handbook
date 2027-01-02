# 23_warp_n64 / 单文件复测

[报告](../intermediate/23_warp_n64.md) / [源码](../../src/intermediate/23_warp_n64.cu)

[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). 当前入口 `gemm_fp16_23_warp_n64`, 采集 ID `m06_warp`, 计时 `cp`, NCU `ncu0/m06_warp.ncu-rep`. KDA 118/123 有效, 原始 2133 项. `sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.peak_sustained` = 682.667 FLOP/SM/周期.

目标函数静态 SASS 为 HMMA ×256、LDGDEPBAR ×7、LDGSTS ×51、LDSM ×96、STG ×16.

- 提取前源码 SHA-256 `1b709a1f15bc2870799b76efec7b5265c72dc0be8e0658c365bb441980e07374`
- 当前 .cu SHA-256 `1d69475cfe0016ade8228fe7408b84b7b41a8542438743356f19ce577ece6765`, 公共头见[迁移清单](../../../tools/driver_manifest.json)
- 采样源码 SHA-256 `eb088c383b63b5f80653fedd83abd90f02315f2daf2582d5de7fb9c1bb4716c5`
- 提取前后目标指令编码 SHA-256 均为 `e908f041b3c2530c0ae7bf9fd9fe2ac6ebe16cbfcc2ccbd50dd4164f5bf3c035`
- 改写前模板版目标指令编码 SHA-256 `44dee1a2ab989df0a5d1a2016376e747e49b847f3d9733919034976dabb1afc4`

### 22_cta_64x256 -> 23_warp_n64

初测通过, 未独立复测. 配对加速比 1.0203x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 6096.309 / 5981.824 | 6110.710 / 5981.739 | +1.87794% / +2.11057% | +1.99426% | 0.37469% | 1.00000% |
| cp | integer | 6104.523 / 5977.621 | 6105.344 / 5977.600 | +2.07882% / +2.09233% | +2.08558% | 0.03076% | - |

### 23_warp_n64 -> wgmma_persistent

初测通过, 未独立复测. 配对加速比 1.4743x.

| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |
|---|---|---:|---:|---:|---:|---:|---:|
| cp | uniform | 5981.824 / 4060.672 | 5981.739 / 4054.144 | +32.11649% / +32.22466% | +32.17058% | 0.84519% | 1.69038% |
| cp | integer | 5977.621 / 4044.117 | 5977.600 / 4044.267 | +32.34571% / +32.34296% | +32.34434% | 0.85226% | - |

[原始筛选与复测](validation.md)仅对应改写前的模板版. 完整历史报告和代码见单文件采样说明中的 before 目录.
