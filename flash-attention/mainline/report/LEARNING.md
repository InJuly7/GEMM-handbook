# 学习进度

已学习 7 / 12.

<details><summary>FlashAttention V1 (1/1)</summary>

- [x] [FA1 Split-KV](../fa1_split_kv.cu) <!-- lesson: fa1.split_kv -->

</details>

<details><summary>FlashAttention V2 (6/6)</summary>

- [x] [FA2 Split-Q / 共享 K/V](../fa2_split_q_kv.cu) <!-- lesson: fa2.split_q_kv -->
- [x] [FA2 K/V 共享存储](../fa2_share_kv.cu) <!-- lesson: fa2.share_kv -->
- [x] [FA2 Q/K/V 共享存储](../fa2_share_qkv.cu) <!-- lesson: fa2.share_qkv -->
- [x] [FA2 Q/K/V 共享 + 寄存器预取](../fa2_share_qkv_prefetch.cu) <!-- lesson: fa2.share_qkv_prefetch -->
- [x] [FA2 QK head-dim 分片](../fa2_tiling_qk.cu) <!-- lesson: fa2.tiling_qk -->
- [x] [FA2 Q/K/V 分片](../fa2_tiling_qkv.cu) <!-- lesson: fa2.tiling_qkv -->

</details>

<details><summary>FlashAttention V3 (0/5)</summary>

- [ ] [FA3 WGMMA MHA 导学](../fa3_wgmma_attention.cu) <!-- lesson: fa3.wgmma_attention -->
- [ ] [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](../fa3_tma_wgmma_attention.cu) <!-- lesson: fa3.tma_wgmma_attention -->
- [ ] [FA3 D64 SS PV 与 Intra-WG overlap](../fa3_intra_overlap_attention.cu) <!-- lesson: fa3.intra_overlap_attention -->
- [ ] [FA3 Warp Specialization 与 KV Cache 调度](../fa3_ws_attention.cu) <!-- lesson: fa3.ws_attention -->
- [ ] [FA3 Cluster TMA multicast 与 TMA epilogue](../fa3_cluster_attention.cu) <!-- lesson: fa3.cluster_attention -->

</details>
