# original · 原版参照

[路线总表](../route.md) · [独立源码](../../../W4A8/reference/original.cu) · 直接父版 — · [复现](../../README.md#复现整核实验)

**上游参照**　mixed 2071.78 μs，265.35 TFLOP/s。unit 2066.61 μs。

H20-3e，M4096 N8192 K8192，E4M3 × MXFP4 G32，FP32 累加、FP16 输出。WGMMA RS，grid 78，block 384，动态共享 161792 B。

[上游 datatype/dequant_fused.cuh#L26](https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/datatype/dequant_fused.cuh#L26) · [packed-fp4-software-decode](../../../third-party/kernel-opt-handbook/kernels/pack/packed_fp4_software_decode.cu)

上游 JIT 特化同时用于 WGMMA 版本逐位校验和同环境性能参照。

两版 JIT 特化指纹及目标 SASS 编码相同，混合输入额外做逐位比对。

## 指标与验证

Tensor 活跃 93.82%，动态 warp 指令 179.03 M。KDA 等待样本最多的位置为 `wgmma.cuh:17` 的 `WARPGROUP.DEPBAR.LE`，barrier 共 53909 个，占全部样本的 39.9%。采样位置只用于定位，节时由 CUDA Event 判断。

### NCU 与目标 SASS

| 指标 | [original](original.md) |
|---|---:|
| Tensor 活跃 % | 93.822 |
| ALU 活跃 % | 14.106 |
| 动态 warp 指令 M | 179.035 |
| 寄存器/线程 | 168.000 |
| 活跃 warp % | 18.750 |
| TMA 读 | 288768.000 |
| TMA 写 | 3008.000 |
| DRAM 读 MiB | 609.268 |
| DRAM 写 MiB | 63.178 |
| L2 命中 % | 66.153 |
| 共享读冲突 | 5650.000 |
| PC 样本 | 135294.000 |
| 数学管线阻塞 PC % | 0.104 |
| 短依赖 PC % | 1.971 |
| 长依赖 PC % | 31.363 |
| 共享写冲突 | 5516.000 |
| 静态 HMMA. | 0 |
| 静态 QGMMA. | 32 |
| 静态 F2FP.F16.E4M3.UNPACK_B | 0 |
| 静态 F2FP. | 44 |
| 静态 PRMT | 136 |
| 静态 LOP3 | 282 |
| 静态 IDP.4A | 68 |
| 静态 LDGSTS | 2 |
| 静态 SYNCS. | 41 |
| 静态 UTMALDG | 9 |
| 静态 UTMASTG | 1 |
| 静态 UTMAPF | 3 |
| 静态 USETMAXREG | 2 |
| 静态 LDS.128 | 17 |
| 静态 LDS.U8 | 0 |
| 静态 SHFL | 44 |
| 静态 LDL. | 0 |
| 静态 STL. | 0 |

每次计时前后检查 33,554,432 个元素。unit 对 FP32 误差为零，mixed 最大绝对误差 1.4329071，相对 L2 0.001877830。批测另与上游 original逐位一致。

<details><summary>七批 CUDA Event 样本，单位 μs</summary>

| 输入 | 顺序 | 每批三次的单次均值 |
|---|---|---|
| unit | fwd | 2066.954613, 2066.186746, 2066.528002, 2067.445278, 2067.861398, 2066.069285, 2065.663973 |
| unit | rev | 2066.954613, 2066.079934, 2066.592058, 2067.072074, 2067.935944, 2066.624006, 2066.538652 |
| unit | aa_fwd | 2067.445278, 2065.695922, 2066.655954, 2067.519983, 2066.474597, 2066.880067, 2066.304048 |
| unit | aa_rev | 2065.674623, 2065.152009, 2064.789295, 2064.864000, 2066.165288, 2064.629396, 2064.127922 |
| mixed | fwd | 2070.826689, 2071.402709, 2070.783933, 2072.010676, 2072.309335, 2070.847988, 2072.319984 |
| mixed | rev | 2072.063923, 2072.298686, 2070.943991, 2071.712017, 2073.098660, 2071.839968, 2071.424007 |
| mixed | aa_fwd | 2070.997397, 2069.994609, 2071.786722, 2072.266738, 2072.565397, 2070.922693, 2071.861267 |
| mixed | aa_rev | 2073.119958, 2073.418617, 2072.874705, 2073.610624, 2073.813279, 2071.349303, 2071.488063 |

</details>

KDA 118/123，原始指标 2133。本地证据 `$OUT/original.ncu-rep`、`$OUT/kda/original/`、`$OUT/original/`。

源码 SHA-256　`85855deb7635f34c30447d8bfb13d12ded82972568a7197a842d78d2d3652228`

目标指令编码 SHA-256　`5c9a2baf83345df7720668e4024aa8a60485871421f62ea84d1193ba0856aa74`
