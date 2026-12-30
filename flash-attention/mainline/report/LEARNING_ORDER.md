# 学习顺序

先完成代码中的先修知识, 再进入相应版本.

1. [FA1 Split-KV](../fa1_split_kv.cu) - `sm_80`
   - warp 间分割 K/V; 跨 warp softmax 归约, P 写入 SMem
   - 先修 Tiled MHA
2. [FA2 Split-Q / 共享 K/V](../fa2_split_q_kv.cu) - `sm_80`
   - warp 负责独立 Q 行; P 保存在寄存器; padding / swizzle
   - 先修 [FA1 Split-KV](../fa1_split_kv.cu)
3. [FA2 K/V 共享存储](../fa2_share_kv.cu) - `sm_80`
   - K/V 共享内存复用
   - 先修 [FA2 Split-Q / 共享 K/V](../fa2_split_q_kv.cu)
4. [FA2 Q/K/V 共享存储](../fa2_share_qkv.cu) - `sm_80`
   - Q 预先驻留寄存器, SMem 复用
   - 先修 [FA2 K/V 共享存储](../fa2_share_kv.cu)
5. [FA2 Q/K/V 共享 + 寄存器预取](../fa2_share_qkv_prefetch.cu) - `sm_80`
   - K/V ldmatrix 寄存器双缓冲
   - 先修 [FA2 Q/K/V 共享存储](../fa2_share_qkv.cu)
6. [FA2 QK head-dim 分片](../fa2_tiling_qk.cu) - `sm_80`
   - Q/K 沿 head dim 分片, V 复用共享空间
   - 先修 [FA2 Split-Q / 共享 K/V](../fa2_split_q_kv.cu)
7. [FA2 Q/K/V 分片](../fa2_tiling_qkv.cu) - `sm_80`
   - QK, PV 分片与共享内存复用
   - 先修 [FA2 QK head-dim 分片](../fa2_tiling_qk.cu)
8. [FA3 WGMMA MHA 导学](../fa3_wgmma_attention.cu) - `sm_90a`
   - 一个 warpgroup 的 QK/PV WGMMA; K-major 物理布局, 四 lane softmax, FP32 O 累计
   - 先修 [FA2 Split-Q / 共享 K/V](../fa2_split_q_kv.cu)
9. [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](../fa3_tma_wgmma_attention.cu) - `sm_90a`
   - SW128 TMA descriptor 与 mbarrier 双缓冲; FP16 MN-major PV 与 E4M3 K-major V 转置, RS P fragment; 因果/完整 Prefill, Split-KV Decode 与 FP32 LSE 合并
   - 先修 [FA3 WGMMA MHA 导学](../fa3_wgmma_attention.cu)
10. [FA3 D64 SS PV 与 Intra-WG overlap](../fa3_intra_overlap_attention.cu) - `sm_90a`
   - 双 P slot, QK(n) 与 PV(n-1) 两组异步 WGMMA; wait_group 1 后运行 online softmax, wait_group 0 后 rescale O; D64 与 Bc64 的 SS PV fragment 及 TMA slot
   - 先修 [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](../fa3_tma_wgmma_attention.cu)
11. [FA3 Warp Specialization 与 KV Cache 调度](../fa3_ws_attention.cu) - `sm_90a`
   - Producer/consumer, setmaxnreg, K/V full-empty mbarrier; 双 consumer warpgroup 的 QK/PV ping-pong; static/dynamic persistent scheduler; ragged cu_seqlens, paged TMA/cp.async gather, append KV, Small-M Decode 与 Split-KV combine; causal/local/softcap mask, FP16/E4M3 输入与独立 CPU reference; FP8 V row-major producer 转置与 col-major TMA 直接搬运
   - 先修 [FA3 D64 SS PV 与 Intra-WG overlap](../fa3_intra_overlap_attention.cu)
12. [FA3 Cluster TMA multicast 与 TMA epilogue](../fa3_cluster_attention.cu) - `sm_90a`
   - 相邻两个 CTA 的 K/V TMA multicast 与 cluster barrier; RS/SS PV 比较及 P shared scratch; SW128 O staging 与 TMA store; GMMA descriptor start address 字段
   - 先修 [FA3 Warp Specialization 与 KV Cache 调度](../fa3_ws_attention.cu)
