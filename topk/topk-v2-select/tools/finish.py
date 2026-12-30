"""Generate compact comparisons against q09 in each hardware batch."""

from pathlib import Path
from report import batches
from results import analyze, records, compare, ROOT, write
from statistics import median


def summary():
    results = []
    for batch, (modes, names) in batches.items():
        if not (ROOT / batch).exists():
            continue
        analyze(batch, modes, 13, names.split())
        for n in names.split()[1:]:
            for m in modes:
                u, v, g, noise, ok = compare(batch, m, "q09", n)
                a, b = (records[batch, m, name] for name in ["q09", n])
                results.append(
                    dict(
                        batch=batch,
                        mode=m,
                        variant=n,
                        base_us=a["us"],
                        us=b["us"],
                        select_us=median(b["times"][0]),
                        repair_us=median(b["times"][1]),
                        forward_gain=u,
                        reverse_gain=v,
                        mean_gain=g,
                        noise=noise,
                        passed=ok,
                    )
                )
    write("vs-q09.csv", results)
    parts = [
        "# 跨输入回归测试",
        "[选择阶段](../README.md) · [逐版报告](route.md) · [全部比较与噪声](../evidence/vs-q09.csv)",
        "下表每行仅比较同一批 q09。时间为完整 TopK 的中位数，单位 μs。节时为正逆序降幅的均值，稳定列要求两序节时都超过 A/A。跨行不做比例推断。",
    ]
    for batch, selected in [
        ("eighth", ["s29", "s34"]),
        ("ninth", ["s34", "s36"]),
        ("control", ["s34", "s36"]),
        ("layout", ["s36", "s39", "s40", "s41"]),
        ("register", ["s36", "s42", "s43", "s45", "s46"]),
        ("keys", ["s40", "s53", "s54", "s55", "s56", "s57"]),
        ("masks", ["s58", "s59", "s60", "s61", "s62"]),
    ]:
        if not (ROOT / batch).exists():
            continue
        parts.append(
            "## "
            + {
                "eighth": "精简主线与组合版",
                "ninth": "四分位点异常",
                "control": "连续取样异常与短行分散输入",
                "layout": "均匀分组采样",
                "register": "短中行分散输入保护",
                "keys": "第二遍复用粗桶号",
                "masks": "寄存器行按向量构造有序掩码",
            }[batch]
        )
        table = [
            "| 输入 | q09 | "
            + " | ".join(f"[{n}]({n}.md) | 节时 | 稳定" for n in selected)
            + " |",
            "|---|---:|" + "---:|---:|---|" * len(selected),
        ]
        for m in batches[batch][0]:
            x = records[batch, m, "q09"]
            line = f"| [{m}](../evidence/{batch}/forward-{m}.log) | {x['us']:.1f} |"
            for n in selected:
                d = next(
                    r
                    for r in results
                    if (r["batch"], r["variant"], r["mode"]) == (batch, n, m)
                )
                line += f" {d['us']:.1f} | {d['mean_gain']:+.2%} | [{'是' if d['passed'] else '否'}](../evidence/{batch}/reverse-{m}.log) |"
            table.append(line)
        parts.append("\n".join(table))
    Path("reports/regression.md").write_text("\n\n".join(parts) + "\n")


def combined(key="combined"):
    latest = key == "confirm"
    if not (ROOT / key).exists():
        return
    modes, names = batches[key]
    variants = names.split()[2:]
    page = [
        "# 21 组掩码版回归" if latest else "# 21 组同批回归",
        "[选择阶段](../README.md) · [逐版对照](route.md) · [所有同批样本](../evidence/times.csv) · [C 计数](../evidence/combined/pmc-C/metrics.csv)".replace(
            "/combined/", f"/{key}/"
        ),
        "各版与 q09 和 r22 还原版共用同一输入、评分地址、计时程序和事件协议。表内按输入分别计算，不对不同输入求平均。两轮均超过 A/A 且平均节时大于 0.5% 才计入稳定过线数。最低节时是该版本在 21 组中的最小平均节时。",
    ]
    allrows = []
    summary_table = [
        "| 版本 | 对 q09 稳定过线 | 最低节时 | 对 r22 稳定过线 | 最低节时 |",
        "|---|---:|---:|---:|---:|",
    ]
    for n in variants:
        line = f"| [{n}]({n}.md) |"
        for p in ("q09", "r22"):
            passed = 0
            gains = {}
            for mode in modes:
                u, v, g, noise, ok = compare(key, mode, p, n)
                passed += int(ok and g > 0.005)
                gains[mode] = g
                allrows.append(
                    dict(
                        parent=p,
                        variant=n,
                        mode=mode,
                        forward=u,
                        reverse=v,
                        mean=g,
                        noise=noise,
                        stable=ok,
                    )
                )
            low = min(gains, key=gains.get)
            line += f" [{passed}/21](../evidence/steps/{key}-{p}-{n}.json) | {low} {gains[low]:+.2%} |"
        summary_table.append(line)
    page.append("\n".join(summary_table))
    grids = (
        [("掩码合并与桶号复用", names.split())]
        if latest
        else [
            ("长短行组合", ["q09", "r22", "s40", "s48", "s49", "s50", "s51", "s52"]),
            ("原始位代表的选择", ["s39", "s47"]),
        ]
    )
    for title, columns in grids:
        page.append("## " + title)
        page.append("完整 TopK 中位数，单位 μs。输入链接指向正序，末列指向逆序。")
        lines = [
            "| 输入 | " + " | ".join(columns) + " | 复测 |",
            "|---|" + "---:|" * len(columns) + "---|",
        ]
        for mode in modes:
            cells = [f"{records[key, mode, n]['us']:.2f}" for n in columns]
            lines.append(
                f"| [{mode}](../evidence/{key}/forward-{mode}.log) | "
                + " | ".join(cells)
                + f" | [逆序](../evidence/{key}/reverse-{mode}.log) |"
            )
        page.append("\n".join(lines))
    if latest:
        page.append("## 每项对两种基线的节时")
        page.append(
            "每格为两序节时均值。† 表示至少一序未超过 A/A 或均值不大于 0.5%。[逐项两序及 A/A](../evidence/confirm.csv)"
        )
        for p in ("q09", "r22"):
            lines = [
                "| 对 " + p + " | " + " | ".join(variants) + " |",
                "|---|" + "---:|" * len(variants),
            ]
            for mode in modes:
                gains = []
                for n in variants:
                    _, _, g, _, ok = compare(key, mode, p, n)
                    gains.append(f"{g:+.2%}" + ("" if ok and g > 0.005 else "†"))
                lines.append("| " + mode + " | " + " | ".join(gains) + " |")
            page.append("\n".join(lines))
    Path(f"reports/{key}.md").write_text("\n\n".join(page) + "\n")
    write(f"{key}.csv", allrows)


if __name__ == "__main__":
    summary()
    combined()
    combined("confirm")
