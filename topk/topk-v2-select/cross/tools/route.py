"""Generate the C selection route, with the source-parent and alternate reduction edge."""

import csv
from pathlib import Path
import json


def data(stem):
    with Path(f"evidence/{stem}.csv").open() as f:
        yield from csv.DictReader(f)


times = {(x["batch"], x["mode"], x["version"]): x for x in data("times")}
counts = {
    (x["batch"], x["mode"], x["version"], x["stage"]): x for x in data("counters")
}
edges = {(x["batch"], x["mode"], x["parent"], x["child"]): x for x in data("compare")}
info = json.loads(Path("edges.json").read_text())


def pct(row, k):
    return f"{float(row[k]):+.3%}"


main = [
    (
        "guard",
        "ak2",
        "b02",
        "双级预取",
        "单热点路径维持两个向量在途。高占比相同分数仍要读完整输入，预取只能改善等待，不能减少必读字节。",
        "选择 VMEM 读不变。与 [3、4 级预取](depth.md) 对照，更深流水未获得稳定的边际收益。不同批收益有波动，见 [首次对照](loads.md) 和 [组合批](fold.md)。",
        "修复仍在重复扫描连续平台。只删去经严格顺序证明不会获胜的区间，并保护不足 4096 项的修复路径。",
        "software-prefetch",
    ),
    (
        "guard",
        "b02",
        "b28",
        "把分数证明并入左边界",
        "保留每个不等项。低分或无序比较项后多保留 K 个位置，向上对齐切点。短修复强制保留 K 个逐位相同副本。",
        "选择阶段需要更多比较，主要节时来自修复指令减少。修复源代码及汇编均未变化。原型 b21 缺少短修复保护，[反例](../evidence/audit/reject.log)证明保护不可单独移除。",
        "热桶溢出时有可能从更高粗桶计数直接得到桶内秩。检验能否降低完整直方图扫描的选择 VALU。",
        "radix-histogram-select",
    ),
    (
        "guard",
        "b28",
        "b31",
        "直接确定溢出热桶的秩",
        "单热点成立时，额外统计更高粗桶。如果热桶大于 K 且更高粗桶不足 K，就写入桶号与剩余名额，其他情况走原搜索。",
        "选择 VALU 降低，修复读取指令维持原值。原前缀存储仅在前缀完成或确定不会运行时用于区间归约。非溢出回退在收集前清零暂用计数。",
        "热桶仍承受每个线程的原子加。先按 32 线程求和，检查 LDS 冲突能否下降以及额外 VALU 的代价。",
        "radix-histogram-select",
    ),
    (
        "shortcut",
        "b31",
        "b32",
        "先归约再写热桶",
        "32 线程求和，每组仅首线程对共享直方图更新一次。硬件 wave64，软件分组为 32。",
        "选择 LDS 冲突明显降低，代价是额外的 VALU。生成器还从 [b29](../src/b29.cu) 添加直接确定秩，逐字检查两条路径得到相同代码。",
        "[b36](shortcut.md) 提早初始化共享边界，检查在已有归约时是否还能省时。首轮 b32 → b36 节时不足 0.5%，不纳入。",
        "hierarchical-reduction",
    ),
]


def page(item):
    batch, p, n, title, mechanism, obs, next_test, strategy = item
    row = edges[batch, "C", p, n]
    assert row["passed"] == "True"
    lines = [
        f"# {n} · {title}",
        f"[路线](route.md) · [源码](../src/{n}.cu) · [父版](../src/{p}.cu) · [差异](../patches/{p}-{n}.diff) · [同批全输入]({batch}.md)",
        "## C 的单变量对照",
        mechanism,
        f"**{p} → {n}** 正序 {pct(row, 'forward')}，逆序 {pct(row, 'reverse')}，平均 {pct(row, 'mean')}。A/A {float(row['noise']):.3%}。两序都过噪声且平均节时大于 0.5%。",
        "BW1102 卡 6，FP32 输入、INT32 索引、856 行、起点 3、行长 131072 − r、K=2048，850 行溢出。表内单位 μs。完整调用采用 HIP event，选择和修复另测。独立 CPU 参考逐索引相同才记录时间。",
        "| 版本 | 正序 / 逆序 | 合并中位 | P10–P90 | 选择 | 修复 |\n|---|---:|---:|---:|---:|---:|",
    ]
    for v in [p, n]:
        t = times[batch, "C", v]
        a, b = [counts[batch, "C", v, k] for k in ("ragged", "repair")]
        lines[-1] += (
            f"\n| {v} | {float(t['forward']):.2f} / {float(t['reverse']):.2f} | {float(t['us']):.2f} | {float(t['p10']):.2f}–{float(t['p90']):.2f} | {float(a['stage_us']):.2f} | {float(b['stage_us']):.2f} |"
        )
    lines.extend(
        [
            "## HCU 指令与冲突",
            "| 内核 | VALU | VMEM 读 | LDS 冲突 | LDS 等待 |\n|---|---:|---:|---:|---:|",
        ]
    )
    for label, stage in (("选择", "ragged"), ("修复", "repair")):
        vals = [
            " → ".join(f"{int(counts[batch, 'C', v, stage][key]):,}" for v in (p, n))
            for key in (
                "SQ_INSTS_VALU",
                "SQ_INSTS_VMEM_RD",
                "SQ_LDS_BANK_CONFLICT",
                "SQ_WAIT_INST_LDS",
            )
        ]
        lines[-1] += f"\n| {label} | " + " | ".join(vals) + " |"
    lines.extend(
        [
            obs,
            "## 下一项对照",
            next_test,
            f"Handbook 分类 `{strategy}`。[配对记录](../evidence/steps/{batch}-{p}-{n}.json) · [校验](../evidence/{batch}/independent.log) · [计数](../evidence/{batch}/pmc-C/metrics.csv) · [设备汇编](../evidence/{batch}/{n}.s.gz) · [哈希](../evidence/{batch}/{n}.sha)",
        ]
    )
    if n == "b32":
        lines.extend(
            [
                "## 跨批和无溢出代价",
                "[确认批](overview.md) 的 C 在正逆序均慢于 b31，不能把 shortcut 批的 1.498% 当作可复现的单点收益。b32 在 P、Q、W 解决了 b31 相对 ak2 的回退。以下从 b32 出发撤去归约，用 b32 作分母。",
                "| 输入 | 关闭归约后正序增加 | 逆序增加 | A/A |\n|---|---:|---:|---:|",
            ]
        )
        for m in "CPQW":
            r = edges["confirm", m, p, n]
            inc = [1 / (1 - float(r[k])) - 1 for k in ("forward", "reverse")]
            if m != "C":
                assert min(inc) > max(0.005, float(r["noise"]))
            lines[-1] += (
                f"\n| {m} | {inc[0]:+.3%} | {inc[1]:+.3%} | {float(r['noise']):.3%} |"
            )
    Path(f"reports/{n}.md").write_text("\n\n".join(lines) + "\n")


def route():
    for item in main:
        page(item)
    rows = [
        "# 从 ak2 出发的选择实验",
        "[入口](../README.md) · [正逆序计时](../evidence/times.csv) · [跨输入判定](../evidence/compare.csv)",
        "目标为 C。前 3 步取同批 guard，最后一步使用 shortcut 中仅相差归约的直接对照。每步单独比较，节时不可连乘。**最后一步仅在本批的 C 过线，跨批不稳定。保留依据是 P、Q、W 的[反向消融](b32.md)。**b32 也可以经 b29 生成，下面按生成父版列出全部实验。",
        "| 性能路线 | 批次 | 平均节时 | A/A |\n|---|---|---:|---:|",
    ]
    for b, p, n, t, *_ in main:
        r = edges[b, "C", p, n]
        rows[-1] += (
            f"\n| {p} → [{n} · {t}]({n}.md) | [{b}]({b}.md) | {pct(r, 'mean')} | {float(r['noise']):.3%} |"
        )
    rows.extend(
        [
            "## 逐版索引",
            "d 系列固定 ay3 的修复代码，e01 固定 bj2 的修复代码。只列首次同批测得的生成边。复测见各批表。撤回版仅列诊断，不用于筛选。",
            "| 生成关系 | 变量 | 批次 | 正序 | 逆序 | 平均 | A/A | 目标与判定 |\n|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for n, d in info.items():
        p = d["parent"]
        target = (
            ("O" if n in ("c04", "c07", "c08", "c09", "d01", "d02", "d05") else "A")
            if n.startswith(("c", "d", "e"))
            else "C"
        )
        results = [(i, t) for i, t in edges.items() if i[1:] == (target, p, n)]
        if not results:
            raise ValueError(f"missing paired timing for {p} -> {n}")
        (b, _, _, _), r = results[0]
        label = (
            "撤回"
            if r["eligible"] != "True"
            else "过线"
            if r["passed"] == "True"
            else "回退"
            if float(r["mean"]) < -0.005
            else "未稳定"
            if float(r["mean"]) > 0.005
            else "±0.5% 内"
        )
        rows[-1] += (
            f"\n| {p} → [{n}](../src/{n}.cu) | [{d['change']}](../patches/{p}-{n}.diff) | [{b}]({b}.md) | {pct(r, 'forward')} | {pct(r, 'reverse')} | {pct(r, 'mean')} | {float(r['noise']):.3%} | {target} {label} |"
        )
    Path("reports/route.md").write_text("\n\n".join(rows) + "\n")


if __name__ == "__main__":
    route()
