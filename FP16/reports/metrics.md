# 指标与分母

[测试方法](../README.md) · [LeetCUDA](leet.md) · [Humming](humming.md)

M 为百万，GB 为十进制十亿字节。分子分母来自同一目标 launch。SM 极差为 100 × (1 − min/max)，PC 为 100 × 原因样本数 / 全部样本数。其余多项相加后除以换算系数。普通读写、异步拷贝、LDSM、TMA 分属不同计数器，普通读写为零不能推出没有访存。

| 显示名 | NCU 原名 | 换算系数 |
|---|---|---:|
| 动态 warp 指令 M | `smsp__inst_executed.sum` | 1e+06 |
| 活跃 warp 占比 % | `sm__warps_active.avg.pct_of_peak_sustained_active` | 1 |
| 寄存器/线程 | `launch__registers_per_thread` | 1 |
| 动态共享 KiB/CTA | `launch__shared_mem_per_block_dynamic` | 1024 |
| HMMA FP16 峰值比 % | `sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed` | 1 |
| HGMMA FP16 峰值比 % | `sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed` | 1 |
| 共享读冲突 M | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | 1e+06 |
| 共享写冲突 M | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` | 1e+06 |
| LDGSTS 经 L1 M | `sm__sass_inst_executed_op_ldgsts_cache_access.sum` | 1e+06 |
| LDGSTS 绕 L1 M | `sm__sass_inst_executed_op_ldgsts_cache_bypass.sum` | 1e+06 |
| DRAM 读 GB | `dram__bytes_read.sum` | 1e+09 |
| L2 命中 % | `lts__t_sector_hit_rate.pct` | 1 |
| ALU 活跃 % | `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed` | 1 |
| SM 活跃极差 % | `sm__cycles_active.min`、`sm__cycles_active.max` | 1 |
| 普通全局读 M | `smsp__sass_inst_executed_op_global_ld.sum` | 1e+06 |
| 普通全局写 M | `smsp__sass_inst_executed_op_global_st.sum` | 1e+06 |
| 普通共享读 M | `smsp__sass_inst_executed_op_shared_ld.sum` | 1e+06 |
| 普通共享写 M | `smsp__sass_inst_executed_op_shared_st.sum` | 1e+06 |
| TMA 读指令 | `smsp__sass_inst_executed_op_tma_ld.sum` | 1 |
| TMA 写指令 | `smsp__sass_inst_executed_op_tma_st.sum` | 1 |
| TMA 归约指令 | `smsp__sass_inst_executed_op_tma_red.sum` | 1 |
| local 读写扇区 | `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`、`l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` | 1 |
| 全局原子及归约扇区 | `l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum`、`l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum` | 1 |
| 全局读扇区 M | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | 1e+06 |
| 全局写扇区 M | `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` | 1e+06 |
| 长依赖 PC % | `smsp__pcsamp_warps_issue_stalled_long_scoreboard`、`smsp__pcsamp_sample_count` | 1 |
| 短依赖 PC % | `smsp__pcsamp_warps_issue_stalled_short_scoreboard`、`smsp__pcsamp_sample_count` | 1 |
| 计算限流 PC % | `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`、`smsp__pcsamp_sample_count` | 1 |
| 屏障 PC % | `smsp__pcsamp_warps_issue_stalled_barrier`、`smsp__pcsamp_sample_count` | 1 |
