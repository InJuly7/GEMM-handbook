"""Summarize all rounds without pooling variants, modes or timing orders."""

from collections import Counter
from pathlib import Path

from route import data, edges, times, pct, counts
from report import schedule


def verdict(r):
    if r["passed"] == "True":
        return "提速"
    if abs(float(r["mean"])) <= 0.005:
        return "持平"
    if max(float(r[k]) for k in ("forward", "reverse")) < -float(r["noise"]):
        return "回退"
    return "未稳定"


def overview():
    modes, versions = schedule["confirm"]
    order = versions.split()
    lines = [
        "# 23 组回归与跨批复测",
        "[入口](../README.md) · [全配对](confirm.md) · [A/A 与原始比例](../evidence/compare.csv) · [计数器](../evidence/counters.csv)",
        "表中时间为 26 个正式样本的合并中位数，单位 μs。各列节时以 ak2 为基线，在每个顺序内先求比例，再取算术平均。平均变化在 ±0.5% 以内记持平。超过该范围还需两个顺序都越过 A/A，才标提速或回退。",
        "| 输入 | "
        + " | ".join(order)
        + " | b31 对 ak2 | b32 对 ak2 | b36 对 ak2 |\n|---|"
        + "---:|" * len(order)
        + "---|" * 3,
    ]
    for m in modes:
        row = []
        for n in order:
            row.append(f"{float(times['confirm', m, n]['us']):.2f}")
        for n in order[-3:]:
            r = edges["confirm", m, "ak2", n]
            row.append(pct(r, "mean") + " " + verdict(r))
        lines[-1] += (
            f"\n| [{m}](../evidence/confirm/forward-{m}.log) | "
            + " | ".join(row)
            + " |"
        )
    lines.extend(
        [
            "## 通过情况",
            "| 参考 | 候选 | 提速 | 持平 | 未稳定 | 回退 |\n|---|---|---:|---:|---:|---:|",
        ]
    )
    for p in order[:4]:
        for n in order[-3:]:
            result = Counter(verdict(edges["confirm", m, p, n]) for m in modes)
            lines[-1] += (
                f"\n| {p} | {n} | "
                + " | ".join(str(result[k]) for k in ["提速", "持平", "未稳定", "回退"])
                + " |"
            )
            print(p, n, dict(result))
    lines.extend(
        [
            "## C 的重复试验",
            "同批父子配对。每行单独判断，禁止选择较快一轮作为结论。不同进程和加载顺序会影响绝对时间。",
            "| 版本 | 批次 | 正序 | 逆序 | 平均 | A/A | 判定 |\n|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for p, n in [
        ("ak2", "b02"),
        ("b02", "b28"),
        ("b28", "b31"),
        ("ak2", "b31"),
        ("ak2", "b32"),
        ("b31", "b32"),
        ("b32", "b36"),
        ("b34", "b36"),
        ("b31", "b37"),
        ("b32", "b38"),
        ("b32", "b40"),
    ]:
        for b in schedule:
            if (b, "C", p, n) not in edges:
                continue
            r = edges[b, "C", p, n]
            lines[-1] += (
                f"\n| {p} → {n} | [{b}]({b}.md) | {pct(r, 'forward')} | {pct(r, 'reverse')} | {pct(r, 'mean')} | {float(r['noise']):.3%} | {verdict(r)} |"
            )
    lines.extend(
        [
            "## 归约的独立代价",
            "b31 是在 b32 中只去掉 32 线程归约的对照。以下只列确认批。C 在不同批次出现方向变化。P、Q、W 的无溢出路径也要通过，不把其中一项的代价藏在总平均中。",
            "| 输入 | b31 → b32 正 / 逆 | A/A | 选择 LDS 冲突 | 选择 VALU | 选择 VMEM 读 |\n|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m in "CPQWFX":
        r = edges["confirm", m, "b31", "b32"]
        cells = [
            " → ".join(
                f"{int(counts['confirm', m, v, 'ragged'][k]):,}" for v in ["b31", "b32"]
            )
            for k in ("SQ_LDS_BANK_CONFLICT", "SQ_INSTS_VALU", "SQ_INSTS_VMEM_RD")
        ]
        lines[-1] += (
            f"\n| {m} | {pct(r, 'forward')} / {pct(r, 'reverse')} | {float(r['noise']):.3%} | "
            + " | ".join(cells)
            + " |"
        )
    lines.extend(
        [
            "## 设备关键路径",
            "[rocprof 原始时间戳](../evidence/trace/C.csv.gz) · [KDA 结果](../evidence/critical.csv)。五组各 546 次内核启动，逐一检查退出码、顺序和资源。扣掉正确性、预热、单阶段计时后，每个版本每组取 24 对同队列调用。表内为选择与修复的中位数，斜线分隔。修复占比按 24 对修复时长总和除以窗口总和。零间隙只表示该工具记录未分出两段间隔。",
            "| 输入 | " + " | ".join(order) + " | b32 修复占比 |\n|---|" + "---:|" * 8,
        ]
    )
    crit = {(r["mode"], r["version"]): r for r in data("critical")}
    for m in "CIXDJ":
        vals = [
            f"{float(crit[m, n]['select_us']):.2f} / {float(crit[m, n]['repair_us']):.2f}"
            for n in order
        ]
        lines[-1] += (
            f"\n| [{m}](../evidence/trace/{m}.csv.gz) | "
            + " | ".join(vals)
            + f" | {float(crit[m, 'b32']['repair_pct']):.2f}% |"
        )
    lines.append(
        "C 的 856 行共 447,326,768 个有效输入字节。按选择阶段设备中位数估算，ak2 约 1.33 TB/s，b32 约 1.38 TB/s。该数仅计一次有效输入，不能视作 HBM 实测带宽或上限。D、J 的修复占比仍超过 80%，选择阶段的收益不能推及其他修复实现。"
    )
    Path("reports/overview.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    overview()
