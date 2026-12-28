# Humming W4A8 · 融合反量化专项

[整核还原路线](route.md) · [源码与方法](../README.md) · [指标定义](#指标定义)

H20-3e，4096 × 8192 × 8192，MXFP4 × E4M3 → FP16。实测对象为完整 GEMM。正数表示节时，独立耗时为两轮 14 个批均值的中位数。

按 mixed 正序和逆序各自的父子中位数计算节时，均值须严格超过 +0.5% 才能直接入选。稳定性另看两种输入的四次配对与 A/A 噪声。

## 解码专项

| 版本 | 父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正序 / 逆序 | 平均节时 | 判定 |
|---|---|---|---:|---:|---:|---|---:|---|
| [scalar](scalar.md) | — | 逐个转换 E2M1 和指数 | 4978.74 | 5012.53 | 109.68 | — | — | 起点 |
| [bits](bits.md) | [scalar](scalar.md) | 直接构造 E4M3 字节 | 4089.93 | 4091.77 | 134.36 | +18.3768% / +18.3146% | +18.3457% | 稳定加速 |
| [table](table.md) | [bits](bits.md) | 预构造两张四字节表，逐元素移位选择 | 2447.12 | 2453.90 | 224.03 | +39.9182% / +40.1809% | +40.0495% | 稳定加速 |
| [prmt](prmt.md) | [table](table.md) | PRMT 查表解码 | 2064.54 | 2069.49 | 265.65 | +15.6908% / +15.6446% | +15.6677% | 稳定加速 |

## 独立对照

| 版本 | 父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正序 / 逆序 | 平均节时 | 判定 |
|---|---|---|---:|---:|---:|---|---:|---|
| [dp4a](dp4a.md) | [prmt](prmt.md) | DP4A 提取指数 | 2066.15 | 2071.43 | 265.40 | -0.1495% / -0.0510% | -0.1002% | 未稳定加速 |
| [lop3](lop3.md) | [prmt](prmt.md) | 用显式 LOP3 合并符号 | 2063.42 | 2069.90 | 265.59 | -0.0170% / -0.0268% | -0.0219% | 未稳定加速 |
| [ptx](ptx.md) | [prmt](prmt.md) | 用上游内联 PTX 选择四个字节 | 2066.82 | 2071.53 | 265.39 | -0.0835% / -0.1113% | -0.0974% | 未稳定加速 |

## 上游参照

| 版本 | 父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正序 / 逆序 | 平均节时 | 判定 |
|---|---|---|---:|---:|---:|---|---:|---|
| [original](original.md) | — | 上游融合反量化 | 2067.03 | 2070.43 | 265.53 | — | — | 独立参照 |

## 指标定义

动态计数来自独立 mixed 采样。PC 占比的分母是该版本的 PC 总样本数，不能换算为可节省时间。

- Tensor 活跃 %　`sm__pipe_tensor_type_hmma_hgmma_qgmma_imma_igmma_bmma_bgmma_cycles_active.avg.pct_of_peak_sustained_elapsed`
- ALU 活跃 %　`sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed`
- 动态 warp 指令 M　`smsp__inst_executed.sum`
- 寄存器/线程　`launch__registers_per_thread`
- 活跃 warp %　`sm__warps_active.avg.pct_of_peak_sustained_active`
- TMA 读　`smsp__sass_inst_executed_op_tma_ld.sum`
- TMA 写　`smsp__sass_inst_executed_op_tma_st.sum`
- DRAM 读 MiB　`dram__bytes_read.sum`
- DRAM 写 MiB　`dram__bytes_write.sum`
- L2 命中 %　`lts__t_sector_hit_rate.pct`
- 共享读冲突　`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`
- PC 样本　`smsp__pcsamp_sample_count`
- 数学管线阻塞 PC %　`smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`
- 短依赖 PC %　`smsp__pcsamp_warps_issue_stalled_short_scoreboard`
- 长依赖 PC %　`smsp__pcsamp_warps_issue_stalled_long_scoreboard`
