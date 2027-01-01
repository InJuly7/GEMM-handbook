"""Two-column detail for the historical H20 captures, in KDA KEY_METRICS order."""
import json
from math import isfinite


# Bind translations to the actual counter names, independent of JSON object order.
LABELS = {
    "launch__grid_size": "网格中的 CTA 总数",
    "launch__block_size": "每个 CTA 的线程数",
    "launch__grid_dim_x": "网格 X 维 CTA 数",
    "launch__grid_dim_y": "网格 Y 维 CTA 数",
    "launch__grid_dim_z": "网格 Z 维 CTA 数",
    "launch__block_dim_x": "线程块 X 维线程数, 原始单位标签为 block",
    "launch__waves_per_multiprocessor": "每个 SM 的调度波数",
    "launch__registers_per_thread": "每线程寄存器数",
    "launch__shared_mem_per_block": "每个 CTA 的共享内存",
    "launch__thread_count": "启动线程总数",
    "launch__occupancy_limit_blocks": "每个 SM 受硬件块数限制的驻留 CTA 上限",
    "launch__occupancy_limit_registers": "每个 SM 受寄存器限制的驻留 CTA 上限",
    "launch__occupancy_limit_shared_mem": "每个 SM 受共享内存限制的驻留 CTA 上限",
    "launch__occupancy_limit_warps": "每个 SM 受 warp 数限制的驻留 CTA 上限",
    "device__attribute_multiprocessor_count": "设备的 SM 数",
    "device__attribute_max_warps_per_multiprocessor": "每个 SM 的最大驻留 warp 数",
    "gpu__time_duration.sum": "本次 NCU 启动耗时",
    "sm__cycles_elapsed.avg.per_second": "SM 平均时钟频率",
    "sm__cycles_elapsed.avg": "SM 经过周期均值",
    "sm__cycles_elapsed.max": "SM 经过周期最大值",
    "smsp__cycles_active.avg": "SM 子分区活跃周期均值",
    "sm__cycles_active.avg": "SM 活跃周期均值",
    "sm__cycles_active.min": "SM 活跃周期最小值",
    "sm__cycles_active.max": "SM 活跃周期最大值",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM 吞吐占持续峰值, elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "内存系统吞吐占持续峰值, elapsed",
    "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed": "内存访问吞吐占持续峰值, elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_active": "L1/TEX 吞吐占持续峰值, active",
    "sm__maximum_warps_per_active_cycle_pct": "理论占用率",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "实测占用率, 活跃 warp 数占上限",
    "sm__warps_active.avg.per_cycle_active": "每活跃周期 SM 活跃 warp 数均值",
    "sm__warps_active.max.per_cycle_active": "每活跃周期 SM 活跃 warp 数最大值",
    "sm__warps_active.min.per_cycle_active": "每活跃周期 SM 活跃 warp 数最小值",
    "smsp__warps_active.avg.per_cycle_active": "每活跃周期 SM 子分区活跃 warp 数均值",
    "smsp__warps_eligible.avg.per_cycle_active": "每活跃周期 SM 子分区可发射 warp 数均值",
    "smsp__warps_eligible.max.per_cycle_active": "每活跃周期 SM 子分区可发射 warp 数最大值",
    "sm__inst_executed.avg.per_cycle_active": "每活跃周期 SM 平均执行指令数",
    "smsp__issue_active.avg.per_cycle_active": "SM 子分区发射周期占活跃周期的平均比值",
    "smsp__issue_active.avg.pct_of_peak_sustained_active": "SM 子分区发射活跃度占持续峰值, active",
    "smsp__inst_executed.avg": "每个 SM 子分区平均执行的 warp 指令数",
    "smsp__inst_executed.sum": "动态 warp 指令总数",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "每条 warp 指令平均执行线程数",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active": "FMA 管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed": "FMA 管线指令吞吐占持续峰值, elapsed",
    "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active": "ALU 管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active": "访存管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed": "访存管线指令吞吐占持续峰值, elapsed",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active": "特殊函数管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active": "地址运算管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active": "双精度管线指令吞吐占持续峰值, active",
    "sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active": "统一数据管线指令吞吐占持续峰值, active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active": "ALU 管线活跃周期占持续峰值, active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active": "FMA 管线活跃周期占持续峰值, active",
    "sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active": "TMA 管线活跃周期占持续峰值, active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "张量管线活跃周期占持续峰值均值, active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": "张量管线活跃周期占持续峰值均值, elapsed",
    "sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed": "张量管线活跃周期占持续峰值最大值, elapsed",
    "sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg": "每个 SM 稠密 BF16 输入 FP32 累加的 HMMA 平均运算量",
    "sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed": "稠密 BF16 输入 FP32 累加的 UTCHMMA 吞吐占持续峰值, elapsed",
    "sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": "张量内存活跃周期占持续峰值, elapsed",
    "smsp__sass_inst_executed_op_utcmma.sum": "UTCMMA 指令总数",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "显存吞吐占持续峰值, elapsed",
    "dram__bytes_read.sum": "显存读取总量",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed": "显存读取吞吐占持续峰值, elapsed",
    "dram__bytes_read.sum.per_second": "显存读取带宽",
    "dram__bytes_write.sum": "显存写入总量",
    "dram__bytes_write.sum.pct_of_peak_sustained_elapsed": "显存写入吞吐占持续峰值, elapsed",
    "dram__sectors_read.sum": "显存读取扇区总数",
    "dram__sectors_write.sum": "显存写入扇区总数",
    "sm__icc_requests.sum": "一级指令缓存未命中后的 ICC 取指请求数",
    "gcc__cache_requests_type_instruction.sum": "下一级指令缓存未命中后的 GCC 取指请求数",
    "l1tex__t_sector_hit_rate.pct": "L1/TEX 扇区命中率, 按有效查找计",
    "lts__t_sector_hit_rate.pct": "L2 扇区命中率, 按有效查找计",
    "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct": "L1/TEX 全局读扇区命中率",
    "l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct": "L1/TEX 全局写扇区命中率",
    "smsp__sass_inst_executed_op_global_ld.sum": "全局内存读指令总数",
    "smsp__sass_inst_executed_op_global_st.sum": "全局内存写指令总数",
    "smsp__sass_inst_executed_op_local_ld.sum": "局部内存读指令总数",
    "smsp__sass_inst_executed_op_local_st.sum": "局部内存写指令总数",
    "smsp__sass_inst_executed_op_shared.sum": "共享内存指令总数",
    "smsp__sass_inst_executed_op_shared_ld.sum": "共享内存读指令总数",
    "smsp__sass_inst_executed_op_shared_st.sum": "共享内存写指令总数",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "L1/TEX 全局读扇区总数",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum": "L1/TEX 全局读查找命中的扇区数",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum": "L1/TEX 全局读查找未命中的扇区数",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum": "L1/TEX 全局写扇区总数",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum": "L1/TEX 全局读请求总数",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum": "L1/TEX 全局写请求总数",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio": "全局写每扇区平均数据量",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 长记分牌等待",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 短记分牌等待",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 固定延迟依赖等待",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 线程块屏障等待",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 内存屏障等待",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 计算管线限流",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, MIO 队列限流",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 局部或全局访存队列限流",
    "smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 纹理队列限流",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 就绪但未被选中",
    "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 等待分支解析",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 指令分派阻塞",
    "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 退出前等待访存完成",
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 无可用指令",
    "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 休眠",
    "smsp__average_warps_issue_stalled_misc_per_issue_active.ratio": "每条发射指令对应的停顿 warp 数, 其他等待",
    "smsp__pcsamp_sample_count": "PC 采样总数",
    "smsp__pcsamp_warps_issue_stalled_long_scoreboard": "PC 样本数, 长记分牌等待",
    "smsp__pcsamp_warps_issue_stalled_short_scoreboard": "PC 样本数, 短记分牌等待",
    "smsp__pcsamp_warps_issue_stalled_wait": "PC 样本数, 固定延迟依赖等待",
    "smsp__pcsamp_warps_issue_stalled_barrier": "PC 样本数, 线程块屏障等待",
    "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle": "PC 样本数, 计算管线限流",
    "smsp__pcsamp_warps_issue_stalled_mio_throttle": "PC 样本数, MIO 队列限流",
    "smsp__pcsamp_warps_issue_stalled_lg_throttle": "PC 样本数, 局部或全局访存队列限流",
    "smsp__pcsamp_warps_issue_stalled_not_selected": "PC 样本数, 就绪但未被选中",
    "smsp__pcsamp_warps_issue_stalled_dispatch_stall": "PC 样本数, 指令分派阻塞",
    "smsp__pcsamp_warps_issue_stalled_drain": "PC 样本数, 退出前等待访存完成",
    "smsp__pcsamp_warps_issue_stalled_no_instructions": "PC 样本数, 无可用指令",
    "smsp__pcsamp_warps_issue_stalled_selected": "PC 样本数, 被选中发射",
    "smsp__pcsamp_warps_issue_stalled_branch_resolving": "PC 样本数, 等待分支解析",
    "smsp__pcsamp_warps_issue_stalled_membar": "PC 样本数, 内存屏障等待",
    "smsp__pcsamp_warps_issue_stalled_sleeping": "PC 样本数, 休眠",
    "smsp__pcsamp_warps_issue_stalled_misc": "PC 样本数, 其他等待",
    "smsp__pcsamp_warps_issue_stalled_tex_throttle": "PC 样本数, 纹理队列限流",
}

# NCU leaves the unit empty for these counts and dimensionless ratios.
COUNT_UNITS = {
    "launch__grid_size": "CTA",
    "launch__block_size": "thread/CTA",
    "launch__grid_dim_x": "CTA",
    "launch__grid_dim_y": "CTA",
    "launch__grid_dim_z": "CTA",
    "launch__waves_per_multiprocessor": "wave/SM",
    "device__attribute_multiprocessor_count": "SM",
    "device__attribute_max_warps_per_multiprocessor": "warp/SM",
    "smsp__issue_active.avg.per_cycle_active": "cycle/cycle",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "thread/warp",
    "sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg": "op/SM",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum": "request",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum": "request",
    "smsp__pcsamp_sample_count": "sample",
}

MISSING = {
    "sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed",
    "sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__sass_inst_executed_op_utcmma.sum",
    "sm__icc_requests.sum",
    "gcc__cache_requests_type_instruction.sum",
}


def detail_rows(directory, name, raw):
    """Read one archived action. Reject mismatched exports before publishing a lesson."""
    keys = json.loads((directory / f"metrics_key_{name}.json").read_text())
    audit = json.loads((directory / "coverage.json").read_text())[name]
    yield from preset_rows(name, raw, keys, audit)


def preset_rows(name, raw, keys, audit):
    if (len(LABELS) != 123 or LABELS.keys() != keys.keys() - {"__kernel_name__", "__derived__"}
            or audit["kernel"] != keys["__kernel_name__"]
            or audit["total"] != 123 or audit["valid"] != 118
            or audit["invalid"] or audit["aliases"] or set(audit["missing"]) != MISSING):
        raise ValueError(f"{name}: unexpected KDA preset or coverage")
    for key, label in LABELS.items():
        value = keys[key]
        if key in MISSING and value is None and key not in raw:
            cell = "N/A (本机 H20-3e 的 NCU 2025.1.1 指标列表无此项)"
        else:
            if (type(value) not in (float, int) or not isfinite(value)
                    or key not in raw or value != raw[key]["value"] or key in MISSING):
                raise ValueError(f"{name}: inconsistent KDA value for {key}")
            unit = raw[key]["unit"] or COUNT_UNITS[key]
            cell = f"{value} {unit}"
            if key == "l1tex__t_sector_hit_rate.pct" and value == 0:
                if raw["sm__sass_inst_executed_op_ldgsts_cache_bypass.sum"]["value"] > 0:
                    label += ", LDGSTS 绕 L1, 有效查找分母未确认, 不能解释为全部未命中"
        yield f"| `{key}`({label}) | {cell} |"
