"""Keep the short-row ablations distinct from imported repair comparisons."""

from pathlib import Path
from route import data, counts, edges, pct
from overview import verdict


def table(batch, modes, pairs):
    head = "| 输入 | 对照 | 父 / 子 μs | 正序 / 逆序节时 | 平均 | A/A | 判定 |\n|---|---|---:|---:|---:|---:|---|"
    for p, n in pairs:
        for m in modes:
            r = edges[batch, m, p, n]
            head += f"\n| [{m}]({batch}.md) | {p} → {n} | {float(r['base_us']):.2f} / {float(r['child_us']):.2f} | {pct(r, 'forward')} / {pct(r, 'reverse')} | {pct(r, 'mean')} | {float(r['noise']):.3%} | {verdict(r)} |"
    return head


def counters(batch, modes, variants, stage):
    rows = [
        "| 输入 | 库 | 分段 μs | VALU | VMEM 读 | LDS 指令 | LDS 冲突 | 寄存器 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in modes:
        for n in variants.split():
            r = counts[batch, m, n, stage]
            cells = [
                f"{int(r[k]):,}"
                for k in (
                    "SQ_INSTS_VALU",
                    "SQ_INSTS_VMEM_RD",
                    "SQ_INSTS_LDS",
                    "SQ_LDS_BANK_CONFLICT",
                    "regs",
                )
            ]
            rows.append(
                f"| [{m}](../evidence/{batch}/pmc-{m}/metrics.csv) | [{n}](../src/{n}.cu) | {float(r['stage_us']):.2f} | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(rows)


def main():
    lines = [
        "# 短行采样、位图合并与联合版交叉验证",
        "[入口](../README.md) · [逐版索引](route.md) · [配对与噪声](../evidence/compare.csv) · [全部分段和计数](../evidence/counters.csv)",
        "每项比较在同一进程内完成。两序分别求耗时比例后再平均。绝对时间为完整 TopK 的合并中位数，单位 μs。A、O 为分散分数，R、T 各有 K 个等距胜者。A、R 走 Register2，O、T 走 Register4。",
        "## 采样和聚合",
        "c01 将中心桶从调用处传入。c02 在中心两侧读取连续 64 项并广播位于中间的桶，c03 在 c02 上再复用桶号。三者都没有在 A 得到稳定节时。c06 略过采样投票，始终对中心桶归约，A 和 O 明显退化。",
        table(
            "short",
            "AO",
            [("b32", "c01"), ("b32", "c02"), ("c02", "c03"), ("b32", "c06")],
        ),
        "## 四项合并",
        "累积位图时，每个对齐 float4 只影响同一个 8 位或 16 位结果字。c04 从 c05 出发，将四个直接入选标志合成掩码后一次原子或。平分候选和尾部单独处理。c07 用 b32 原动态位宽直接验证合并。c08 和 c09 分别在 c04 后加入采样复用和中心广播。全部保留 b32 的长行路径和修复代码。",
        table("short", "AORT", [("b32", "c05"), ("c05", "c04"), ("b32", "c04")]),
        "### 换序与组合",
        table(
            "compact",
            "AORT",
            [
                ("b32", "c04"),
                ("b32", "c07"),
                ("c07", "c04"),
                ("c04", "c08"),
                ("c08", "c09"),
            ],
        ),
        "### 短行选择的 HCU 证据",
        "O 的 LDS 指令减少，但 LDS 冲突增多。R、T 的冲突下降。需要同时查看指令、冲突及两序计时。",
        counters("short", "AORT", "b32 c05 c04", "ragged"),
        "## 独立的联合版复核",
        "从相邻实验目录冻结 aw1、av3、ay3、ay4。主程序仍来自 ak2。仅把这些版本用作跨实现对照，不将其归为固定修复的选择优化。[aw1 到 ay3 的差异](../patches/aw1-ay3.diff)包括压缩后的缓存、窗口估计和精确计数，无法用两版时间单独推断其中任一项的收益。[av3 到 ay4 的差异](../patches/av3-ay4.diff)单列。",
        table("joint", "CHDJIXZFL", [("aw1", "ay3"), ("av3", "ay4")]),
        "### 联合版的修复计数",
        counters("joint", "CHDJ", "aw1 ay3 av3 ay4", "repair"),
        "## 新增设备时间戳",
        "[原始时间戳](../evidence/short_trace/C.csv.gz) · [各版本的 KDA 归因](../evidence/extended_critical.csv) · [边界校验](../evidence/extended/window.log)。下表依次列出选择和修复的设备中位数，单位 μs。这里使用 rocprof，不与无 profiler 的计时混合。",
    ]
    crit = {(r["mode"], r["version"]): r for r in data("extended_critical")}
    for modes, versions in [
        ("AORT", "b32 c01 c04 c05 c06 c07 c08 c09"),
        ("CHDJIX", "ak2 b32 aw1 ay3 av3 ay4"),
    ]:
        names = versions.split()
        rows = ["| 输入 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for m in modes:
            cells = [
                f"{float(crit[m, n]['select_us']):.2f} / {float(crit[m, n]['repair_us']):.2f}"
                for n in names
            ]
            rows.append(
                f"| [{m}](../evidence/short_trace/{m}.csv.gz) | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("\n".join(rows))
    Path("reports/followup.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
