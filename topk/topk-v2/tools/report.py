"""Render adjacent experiments from audited logs. Run in topk-v2/."""

import contextlib
import io
import json
from pathlib import Path
from statistics import median
import sys
import results as r
from catalog import meta

sys.path.insert(0, str(Path("../../.agents/skills/kernel-decompose/scripts").resolve()))
import check_step

main = "p00 p01 p02 p03 p04 p05 q06 q07 q08 q09".split()
nexts = (
    dict(zip(main, main[1:]))
    | dict(zip(r.R, r.R[1:]))
    | {"q09": "z_unroll", "p06": "p07", "p07": "y_grid", "q10": "q11", "q11": "q12"}
)
sections = [
    ("性能主线", main),
    ("原版还原", r.R),
    ("精简过程与反向消融", sorted(set(meta) - set(main + r.R))),
]
ref = "https://github.com/maxiaobetter/sglang-das/blob/236bc3a6ced0abc3bb79f025cdd46e0946796759/python/sglang/kernels/"
paths = {
    "K": "jit/csrc/deepseek_v4/topk_v2.cuh",
    "I": "jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh",
    "P": "ops/attention/dsv4/topk.py",
}
out = Path("reports")
lesson_file = Path("../../third-party/kernel-opt-handbook/curriculum.json")
lessons = {a["id"]: a["path"] for a in json.loads(lesson_file.read_text())["lessons"]}
questions = {
    "p00": "有 850 行注定超过候选容量。选择阶段仍执行第二遍收集，按最多省去该阶段一半估计，整次有约 10% 空间。",
    "p01": "修复占时已接近九成。每个比特都全量重读，32 轮降至 4 轮有较大空间，但直方图会新增写竞争。",
    "p02": "阈值扫描仍用 32 位标量读。主体改成 128 位后，该部分的读指令理论上约为四分之一，写出和排名不变。",
    "p03": "行内绝大多数分数相同，集中写入少数 digit。即使读指令减少，LDS 同址更新依然密集。",
    "p04": "C 的阈值在正规负值桶中。已经知道粗桶，四次扫描中有两次可省，需确认传输成本和特殊值回退。",
    "p05": "末列必选，修复不得提前结束。每行需扫描约 128 个 1024 列窗口，排名开销会随窗口数累积。",
    "q06": "同分位图裁剪后还要全量读回分数。严格胜者数量有上界，可用约 8 KiB 换一次扫描。",
    "q07": "每行的四次 32K 窗口都有两轮排名。扩大窗口预计压低排名次数，但不减少分数读量。",
    "q08": "修复只发 72 块，资源上限允许 144 块同时驻留。扩大网格可能隐藏等待，代价是尾波和空块。",
    "q09": "修复仍有长循环。先对照只改变展开提示的版本，检查静态读指令和寄存器成本。",
}


def link(n):
    return f"[{n}]({n}.md)" if n else "—"


def origin(loc):
    if loc == "I510old":
        return (
            "[父版 I510]("
            + ref.replace(
                "236bc3a6ced0abc3bb79f025cdd46e0946796759",
                "9a0f4fa266292d293f55f0d6357a353f4df624fd",
            )
            + paths["I"]
            + "#L510)"
        )
    return f"[{loc}]({ref}{paths[loc[0]]}#L{loc[1:]})"


def fmt(x):
    return f"{x:+.3%}"


def data(v, b=None, m="C"):
    return r.records[b or meta[v][1], m, v]


def compare(a, b, batch=None, m="C"):
    return r.compare(batch or meta[b][1], m, a, b)


def category(n):
    if n in main:
        return "主线"
    if n.startswith("r"):
        return "还原"
    return "实验"


def anchor(n):
    parent = meta[n][0]
    s = r.sources[n].read_text().splitlines()
    if not parent:
        return next(i + 1 for i, line in enumerate(s) if "void repair_exact" in line)
    before = r.sources[parent].read_text().splitlines()
    return next(i + 1 for i, (x, y) in enumerate(zip(before, s)) if i >= 4 and x != y)


def edge(n):
    a, b, title, lesson, *_ = meta[n]
    if not a:
        return ["—"] * 4
    x, y, g, t, ok = compare(a, n)
    if n in main:
        assert ok and g > 0.005
    case = {
        "noise": t,
        "rounds": [
            dict(parent_ok=True, child_ok=True, parent_us=p, child_us=q)
            for p, q in zip(data(a, b)["A"], data(n, b)["A"])
        ],
    }
    path = r.ROOT / "steps" / (n + ".json")
    path.parent.mkdir(exist_ok=True)
    payload = dict(
        parent="../../" + str(r.sources[a]),
        child="../../" + str(r.sources[n]),
        strategy=lesson,
        cases={"C": case},
    )
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        try:
            check_step.check(path, lesson_file, ["C"], "C")
            verified = True
        except ValueError as error:
            if str(error) != "至少一轮未超过噪声，保留该版本，不计为稳定加速":
                raise
            print(error)
            verified = False
    assert verified == ok
    checks.append(n + "\n" + log.getvalue())
    return [f"{fmt(x)} / {fmt(y)}", fmt(g), f"{t:.3%}", "稳定" if ok else "未稳定"]


def signal(v, k, b, m="C"):
    row = data(v, b, m)
    c = row["pmc"][k]
    return "、".join(
        f"{title} {c[key]:,}"
        for title, key in [
            ("读", "SQ_INSTS_VMEM_RD"),
            ("LDS", "SQ_INSTS_LDS"),
            ("冲突", "SQ_LDS_BANK_CONFLICT"),
        ]
    )


def pair(n, other, b, m="C"):
    a, btime = data(n, b, m), data(other, b, m)
    x, y, g, t, ok = compare(n, other, b, m)
    verdict = "超过门槛" if g > 0.005 else "回退" if g < -0.005 else "落在 ±0.5% 内"
    return f"{link(n)} → {link(other)} 在 {b}/{m} 从 {a['us']:.2f} 到 {btime['us']:.2f} μs，平均节时 {fmt(g)}，{verdict}，{'两序均超过噪声' if ok else '未通过两序稳定性检查'}。"


def report(n, values, wait):
    a, b, title, lesson, k, loc, desc = meta[n]
    row = data(n)
    nxt = nexts.get(n)
    valid = nxt and (b, "C", nxt) in r.records
    obs = "选择" if k == 0 else "修复"
    s = f"""# {n} · {title}

[路线](route.md) · [本版源码](../{r.sources[n]}#L{anchor(n)}) · 直接父版 {link(a)} · {origin(loc)} · [方法](../methods.md)

"""
    if nxt:
        nb = b if valid else meta[nxt][1]
        j = meta[nxt][4]
        stage = ["选择", "修复"][j]
        nr = data(n, nb)
        s += f"""## 下一步验证 · {meta[nxt][2]}

{questions.get(n, "")}在 {nb}/C，{stage}阶段独立中位数 {median(nr["times"][j]):.2f} μs，{signal(n, j, nb)}。

**改动与判据**　{meta[nxt][-1]}固定输入与剩余路径，要求全部索引一致，正逆序都超过噪声且平均节时超过 +0.5%。

**实验回看**　{pair(n, nxt, nb)}后者{stage}耗时 {median(data(nxt, nb)["times"][j]):.2f} μs，{signal(nxt, j, nb)}。

"""
    s += f"""## 本版证据 · {category(n)}

{desc}

**{obs}阶段**　"""
    if a:
        prev = data(a, b)
        same = (
            r.isa[a, ("ragged", "repair")[k]]["signature"]
            == r.isa[n, ("ragged", "repair")[k]]["signature"]
        )
        s += f"""从 {median(prev["times"][k]):.2f} 到 {median(row["times"][k]):.2f} μs。相关函数的设备汇编文本{"相同，另核对运行时参数" if same else "有差异，静态差异本身不能证明加速"}。

{pair(a, n, b)}正序 / 逆序节时 {values[0]}，A/A 噪声 {values[2]}。[两序原样本](../evidence/steps/{n}.json) · [判定记录](../evidence/checks.log)

"""
    else:
        s += f"""中位数 {median(row["times"][k]):.2f} μs。以此为起点。

"""
    for batch, mode in {
        "z_ballot": [("ties", "Z")],
        "z_merge": [("ties", "Z")],
        "x_reg2": [("path", "R")],
        "x_reg4": [("path", "T")],
        "x_noexit": [("path", "P")],
        "r17": [("stress", "H")],
        "r18": [("stress", "H")],
        "r19": [("emit", "F")],
        "r20": [("emit", "F")],
        "r21": [("emit", "S"), ("emit", "M")],
    }.get(n, []):
        s += f"**分支复核**　{pair(a, n, batch, mode)}{obs}阶段从{signal(a, k, batch, mode)} 变为{signal(n, k, batch, mode)}。\n\n"
    for v, txt in notes.items():
        if n == v:
            s += txt + "\n\n"
    s += f"""S3 · BW1102 gfx938 · 72 CU。{b}/C 为 856 行，FP32 步长 131076，窗口 131072−行号，起点 3。{row["count"]} 行触发修复，Top2048 输出 int32。CPU 按分数、低索引处理同分，再按索引升序，还原偏移。1,753,088 项零差异，两端哨兵及队列通过。另测 B 的短行、特殊值与跨窗边界。

| 版本 | 清计数 + 选择 + 修复 μs | P10–P90 μs | 千行/s | 选择 μs | 修复 μs |
|---|---:|---:|---:|---:|---:|
"""
    vs = [v for v in [a, n, nxt if valid else None] if v]
    for v in vs:
        z = data(v, b)
        s += f"| {link(v)} | {z['us']:.2f} | {z['range'][0]:.2f}–{z['range'][1]:.2f} | {856000 / z['us']:.2f} | {median(z['times'][0]):.2f} | {median(z['times'][1]):.2f} |\n"
    s += (
        """
## HCU 指标

每格依次为**选择 / 修复**。动态计数按单次 launch，分段事件另测。外存按 DTK 请求宽度模型估算。汇编列为全函数静态指令条数，包含未走的分支。

| 指标 | """
        + " | ".join(link(v) for v in vs)
        + " |\n|---|"
        + "---:|" * len(vs)
        + "\n"
    )

    def line(label, f):
        return (
            "| "
            + label
            + " | "
            + " | ".join(" / ".join(f(v, data(v, b), i) for i in [0, 1]) for v in vs)
            + " |\n"
        )

    for label, key in [
        ("CTA 数", "grid"),
        ("VGPR / 线程", "reg"),
        ("LDS B / CTA", "lds"),
        ("私有 B / 线程", "local"),
        ("驻留上限 CTA/CU", "active"),
    ]:
        s += line(label, lambda v, d, i: str(d[key][i]))
    for label, key in [
        ("VALU", "SQ_INSTS_VALU"),
        ("VMEM 读", "SQ_INSTS_VMEM_RD"),
        ("VMEM 写", "SQ_INSTS_VMEM_WR"),
        ("LDS 指令", "SQ_INSTS_LDS"),
        ("LDS 冲突", "SQ_LDS_BANK_CONFLICT"),
        ("LDS 等待事件", "SQ_WAIT_INST_LDS"),
    ]:
        s += line(label, lambda v, d, i: f"{d['pmc'][i][key]:,}")
    s += line(
        "L2 命中 %",
        lambda v, d, i: f"{d['pmc'][i]['hit_pct']:.2f}"
        if d["pmc"][i]["hit_pct"] is not None
        else "—",
    )
    for label, key in [
        ("外部读 MiB", "read_bytes_model"),
        ("外部写 MiB", "write_bytes_model"),
    ]:
        s += line(label, lambda v, d, i: f"{d['pmc'][i][key] / 2**20:.2f}")
    for label, key in [
        ("静态 global_load_dwordx4", "wide"),
        ("静态 ds_read_b128", "read128"),
        ("静态 ds_write_b128", "write128"),
        ("静态 s_barrier", "barrier"),
        ("静态 s_waitcnt", "wait"),
    ]:
        s += line(label, lambda v, d, i: str(r.isa[v, ("ragged", "repair")[i]][key]))
    if b == "final":
        for key in [
            "SQ_WAVES",
            "SQ_INSTS_BRANCH",
            "SQ_WAIT_CNT_VM",
            "SQ_WAIT_CNT_LGKM",
            "SQ_WAIT_BARRIER",
        ]:
            s += line("rocprof " + key, lambda v, d, i: f"{wait[v, i][key]:,}")
    other = []
    for (batch, m, v), d in r.records.items():
        if v != n or m == "C":
            continue
        c = d["pmc"][k]
        g = fmt(compare(a, n, batch, m)[2]) if (batch, m, a) in r.records else "—"
        other.append(
            f"| {batch}/{m} | {d['count']} | {d['us']:.2f} | {g} | {c['SQ_INSTS_VMEM_RD']:,} | {c['SQ_LDS_BANK_CONFLICT']:,} |"
        )
    if other:
        s += (
            f"""
### 非筛选输入

| [批次与输入](../methods.md) | 溢出 | 总 μs | 相对同批父版 | {obs}读 | {obs}冲突 |
|---|---:|---:|---:|---:|---:|
"""
            + "\n".join(other)
            + "\n"
        )
    s += f"""
每块 1024 线程，逻辑 warp32，物理 wave64。队列容量 {row["cap"]}。DTK 26.04.1，hipcc -O3，正逆序各 13 组，每组 3 次。无逐 PC 等待样本，计数变化仅支持机制分析。[构建与产物](../evidence/{b}/{n}.sha) · [汇编](../evidence/{b}/{n}.s.gz) · [正序](../evidence/{b}/forward-C.log) · [逆序](../evidence/{b}/reverse-C.log) · [hipprof](../evidence/{b}/pmc-C/metrics.csv) · [指标表](../evidence/counters.csv) · [关联课程 {lesson}](../../../third-party/kernel-opt-handbook/{lessons[lesson]})
"""
    (out / (n + ".md")).write_text(s)


notes = {
    "p02": "从 32 轮降到 4 轮后，修复的 LDS 冲突从 0 增至约 2.18 亿。这里的主要收益来自减少扫描，后续再处理冲突。",
    "p03": "[y_scalar4](y_scalar4.md) 在 clean 批保持四项分工但限制加载合并，比 p02 更慢。四项分工本身解释不了宽读的收益。",
    "p04": "投票后修复 VALU 增加，冲突却降低约两个数量级。投票处理同一物理 wave 的重复更新，和选择阶段以 32 lane 归约的 r18 不同。",
    "p05": "[单传提示](y_hint.md) 落在门槛内。若一行有一个更大的无穷值，粗桶内名次就是 2047。直接在桶内找第 2048 项会改变截止值或同分配额。传输和消费共同定义这一步。",
    "q06": "[z_vote](z_vote.md) 只改变造位方式，[z_union](z_union.md) 只改变共享内存。两项都没有改善 C，后继沿用独立缓冲和原子置位。",
    "q07": "严格胜者条数有上界。若不先裁剪同分项，按索引取前 K 个置位可能把行尾更大分数挤掉。与 [z_exit](z_exit.md) 比较可检查循环出口的代价。",
    "q08": "更宽的窗口节省排名，未减少读指令。每块 LDS 增至 26,768 B，仍可驻留两块。主线中此步最接近门槛。",
    "q09": "恢复完整队列见 [q10](q10.md)，位图转置见 [z_trans](z_trans.md)。跨负载差异见[总表](../README.md)。后续最值得单独测的是选择端在首尾异桶时的局部聚合，现有 r17 只覆盖首尾相同，无法估计该分支的收益。",
    "r10": "冲突指标下降仍伴随时间回退，不能按单个冲突计数筛选。",
    "r17": "H 保持同一负载比较 r16 与 r17，能隔离局部累积。C 与 H 还存在对齐差异，不能把跨输入变化都归给末列。",
    "r22": "本页比较的是修复块数上限。整个提交的效果见 [r00 与 r22](../README.md)，原生 [JIT 测试](../evidence/upstream/tests.log) 另列。",
    "z_rank": "修复出现 164 B 私有存储，汇编含 Folded Spill，驻留块上限降至 1。回退同时受循环和溢出影响。不能把整个差值归因于 shuffle。",
    "x_noexit": "C 的六条快路只在首窗输出，P 把这种情况扩到全部 856 行，扩大早退差距。",
    "x_reg2": "C 不走 Register2。直接证据看下表 R，同样长度改走 Streaming 后才有可比结果。",
    "x_reg4": "C 不走 Register4。直接证据看下表 T，不能根据 C 的波动判断寄存器路径。",
    "x_allscan": "这是直接跳过选择的极端对照，队列变为 856 行。需保留目标实现的非溢出快路，不能从 C 推导任意行都该修复。",
}
checks = []


def render():
    wait = r.load()
    assert set(meta) == set(r.sources) and len(meta) == 76
    assert all((n, k) in r.isa for n in meta for k in ("ragged", "repair"))
    out.mkdir(exist_ok=True)
    lines = [
        "# TopK v2 · 逐版测试",
        "",
        "[结论](../README.md) · [策略覆盖](../coverage.md) · [复现](../methods.md) · [原始样本](../evidence/)",
        "",
        "C 为上游 128K 高溢出输入。每行只比较本批直接父版。稳定表示两序各自超过 A/A，主线还要求平均节时严格超过 +0.5%。点版本读报告，点改动读源码。",
        "",
    ]
    manifest = {}
    for heading, names in sections:
        lines += [
            "## " + heading,
            "",
            "| 版本 | 父版 | 改动 | 批次 | μs | 正序 / 逆序 | 平均节时 | A/A | 稳定性 |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for n in names:
            a, b, title, lesson, k, loc, desc = meta[n]
            values = edge(n)
            report(n, values, wait)
            lines.append(
                f"| {link(n)} | {link(a)} | [{title}](../{r.sources[n]}#L{anchor(n)}) | {b} | {data(n)['us']:.2f} | "
                + " | ".join(values)
                + " |"
            )
            manifest[n] = dict(
                parent=a,
                batch=b,
                role=category(n),
                change=title,
                path=str(r.sources[n]),
                line=anchor(n),
                reference=origin(loc),
                lesson=lesson,
                example=lessons[lesson],
                stage=["ragged", "repair"][k],
                report=f"reports/{n}.md",
            )
        lines.append("")
    (out / "route.md").write_text("\n".join(lines))
    (r.ROOT / "checks.log").write_text("\n".join(checks))
    (r.ROOT / "catalog.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(len(manifest), "versions,", len(checks), "edges")


if __name__ == "__main__":
    render()
