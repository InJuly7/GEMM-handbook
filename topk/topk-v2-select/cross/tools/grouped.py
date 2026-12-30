"""Keep comparisons across imported kernels independent of the short-register experiments."""

from pathlib import Path
from route import data, counts, edges, pct
from followup import table
from overview import verdict


def phase_table(batch="grouped"):
    rows = [
        "| 输入 | 版本 | HIP 完整 μs | 正 / 逆节时 | A/A | 对 ay3 | 选择 μs | 修复 μs | 跨度 μs |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in data(batch + "_critical"):
        m, n = r["mode"], r["version"]
        if n == "ak2":
            continue
        if n == "ay3":
            event = edges[batch, m, "ay3", "bd2"]["base_us"]
            gain = noise = result = "基线"
        else:
            stat = edges[batch, m, "ay3", n]
            event = stat["child_us"]
            gain = f"{pct(stat, 'forward')} / {pct(stat, 'reverse')}"
            noise = f"{float(stat['noise']):.3%}"
            result = verdict(stat)
        rows.append(
            f"| [{m}](../evidence/{batch}_trace/{m}.csv.gz) | [{n}](../src/{n}.cu) | {float(event):.2f} | {gain} | {noise} | {result} | {float(r['select_us']):.2f} | {float(r['repair_us']):.2f} | {float(r['span_us']):.2f} |"
        )
    return "\n".join(rows)


def model():
    rows = [
        "| 输入 | 版本 | 分组尾部向量 | 全组命中的波次 | 总波次 | 选择 VALU | VMEM 读 | SQ_WAIT_INST_LDS | VGPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    asm = {r["version"]: r for r in data("isa") if r["stage"] == "ragged"}
    sims = {(r["mode"], int(r["stripes"])): r for r in data("grouped_model")}
    for m in "CHJXL":
        for k, n in enumerate(("ay3", "bd2", "bf1", "bf2")):
            c = counts["grouped", m, n, "ragged"]
            pred = sims[m, k] if k else None
            estimates = [
                f"{int(pred[name]):,}" if pred else "—"
                for name in ["tail_vectors", "all_fast_waves", "waves"]
            ]
            actual = [
                f"{int(c[name]):,}"
                for name in ["SQ_INSTS_VALU", "SQ_INSTS_VMEM_RD", "SQ_WAIT_INST_LDS"]
            ]
            rows.append(
                f"| [{m}](../evidence/grouped/pmc-{m}/metrics.csv) | {n} | "
                + " | ".join(estimates + actual + [asm[n]["vgpr"]])
                + " |"
            )
    return "\n".join(rows)


def main():
    lines = [
        "# 分组判断平台的交叉验证",
        "[入口](../README.md) · [原始对照](grouped.md) · [设备时间戳](../evidence/grouped_critical.csv) · [逐版资源](../evidence/isa.csv)",
        "在 S3 卡 6 保留 ak2 主程序，按 ak2、ay3、bd2、bf1、bf2 加载冻结的共享库，再逆序复测。三个外部候选的修复指令与 ay3 相同，ak2 只承担驱动与历史参照。C、H 的起点和高分项位置都不同。J 每隔 16 项扰动，X 有两个缺口，L 最大长度 819200。",
        "[bd2](../patches/ay3-bd2.diff) 检查一个 float4 的两个 64 位值。[bf1](../patches/bd2-bf1.diff) 每线程同时检查两个相隔 1024 个 float4 的向量，并提前载入下一组。[bf2](../patches/bd2-bf2.diff) 一次检查三个，直接载入当前组。余下不满组的向量逐项判断。[bf1 与 bf2](../patches/bf1-bf2.diff) 同时改变了分组和预取，两者的差距不能单独归给分组大小。",
        "## 相对 ay3 的完整计时与两阶段",
        "完整计时使用无 profiler 的 HIP event，按两个顺序分别比较 13 轮中位数。超过最大 A/A 且平均节时超过 0.5% 才计为提速。右侧三列为独立 rocprof 时间戳，每组 24 对调用，分别取中位数，不能用分项直接还原总计时。",
        phase_table(),
        "bf1 与 bf2 相对 ay3 都在 C、H、J、X 过线。L 中 bf1 平均节时 0.44%，未达门槛，bf2 回退 6.32%。bd2 的 L 连续两批提速、J 连续两批回退，C 则由上一批节时 1.21% 变成本批回退 1.38%，方向未复现。",
        "在 C 上，ay3 → bf2 的选择由 322.56 降至 295.68 μs，修复由 128.80 到 130.40 μs。在 L 上选择由 346.08 增至 372.88 μs，修复近乎不变。两种变化都集中在选择阶段。",
        "## 分组和实际计数",
        "[输入模型](../tools/paired_model.py) 依据起点、位级相等、采样锚点和组内步长推算[各波命中数](../evidence/grouped_model.csv)。分组尾部向量是每线程不够组成下一组而改用逐项访问的完整 float4，未计行尾不足 4 项的标量。波次只计执行分组判定的有效线程。后四列来自 PMC 和汇编。",
        model(),
        "L 中 bf2 的 VALU 指令显著减少，VMEM 读指令与 ay3 相同，耗时仍增加。bf2 在同一循环迭代内装载三个向量，取消了下一轮预取，而 bf1 保留提前装载。分组和预取同时变化，无法从这些计数单独确认 L 回退的原因。C 与 L 上三个版本的编译器静态 VGPR 数都为 61。",
        "## 同一驱动下的对照",
        table("grouped", "CHJXL", [("bd2", "bf1"), ("bd2", "bf2"), ("bf1", "bf2")]),
        "[独立编译](../evidence/grouped_checks/standalone.log) · [前缀边界](../evidence/grouped_checks/frontier.log) · [复用测试](../evidence/grouped_checks/reuse.log) · [窗口](../evidence/grouped_checks/window.log)",
    ]
    lines.extend(
        [
            "## 切换点和六组复测",
            "另起进程，按 ak2、ay3、bd2、bf2、bg1 加载，使用与上表一致的测试方法。仅在逐项判等的分支中，[bg1](../patches/bf2-bg1.diff) 在有效长度达到 262144 时选 bd2，低于该值选 bf2，左侧对齐填充不计入长度。C、H、J、F、X 都在门槛下，L 在门槛上。不同批次单独比较。",
            phase_table("gate"),
            "以 ay3 为基线，C、H、J、L、X 提速，F 在 ±0.5% 内。C 的选择 321.92 → 296.32 μs，修复 129.28 → 129.68 μs。L 的选择 346.24 → 324.64 μs，修复 26.80 → 26.64 μs。F 的两序节时为负，平均仅慢 0.13%。",
            "相对相同长度的固定版本，bg1 在 H 比 bf2 慢 0.93%，在 L 比 bd2 快 0.94%。同一分支的逻辑相同，编译结果仍可不同。L 中 bg1 的选择 VALU 为 8280612，固定 bd2 为 9663012，VMEM 读同为 465408。",
            "### 对照相同长度下的固定实现",
            table("gate", "CHJFX", [("bf2", "bg1")]),
            table("gate", "L", [("bd2", "bg1")]),
            "### 边界核验",
            "[独立输入](../tools/gate_inputs.py) 的长度从 262140 到 262147，每档 8 行，起点覆盖 0 到 7，另测空起点指针。输入包含前缀扰动、双缺口、稀疏胜者、非有限值和整段胜者。加一行短哨兵，每库验证 266240 个索引。本项只检查结果，不在边界测吞吐。",
            "[窗口附近的索引](../evidence/gate_checks/gate_inputs.log) · [分段计时](../evidence/gate_critical.csv) · [复用](../evidence/gate_checks/reuse.log) · [完整计数](gate.md)",
        ]
    )
    Path("reports/groups.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
