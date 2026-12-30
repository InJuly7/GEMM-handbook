# FlashAttention 主线

[学习顺序](LEARNING_ORDER.md) / [学习进度](LEARNING.md)

按版本阅读 [12 个手写 CUDA 实现](../). 每个程序都能单独选择, V3 的共用头文件和源码放在同一目录.

| 版本 | 实现数 | 阅读路线 |
|---|---:|---|
| [V1](v1.md) | 1 | [Split-KV](../fa1_split_kv.cu) 中, 多个 warp 如何交换 P 并完成归约? |
| [V2](v2.md) | 6 | 从 [Split-Q](../fa2_split_q_kv.cu) 到 [Q/K/V 分片](../fa2_tiling_qkv.cu), 哪些数据可以常驻寄存器或复用共享内存? |
| [V3](v3.md) | 5 | 从 [WGMMA](../fa3_wgmma_attention.cu) 到 [TMA 双缓冲](../fa3_tma_wgmma_attention.cu), 再比较 [warp 分工](../fa3_ws_attention.cu) 与 [cluster](../fa3_cluster_attention.cu). |

查线程布局时, 先看 [ldmatrix 地址映射](figure/v1/ldmatrix_x2_x2_trans_x4_lane_address_register.svg) 和 [MMA 寄存器布局](figure/v1/mma_m16n8k16_warp_register_layout.svg), 再沿各版图解追踪 QK, softmax 和 PV.
