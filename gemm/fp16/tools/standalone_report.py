"""Publish only standalone FP16 captures. Original template captures remain historical."""
from decimal import Decimal
import driver
from hashlib import sha256
import json
from os.path import relpath
from statistics import median

from check import ADMISSION, CASES, TAGS
from experiment_metadata import header
from kda_details import LABELS as PRESET
from lineage import FAILED_PREPACK, BASE, HISTORY, MAINLINE, PLAN, inventory, path_for
from report import FIELDS, INDEX, PAGES, UPSTREAM, save, save_index, value
from standalone import kernel_name, verify_source, verify_sources

DIRECTORY = BASE / "experiments/report/standalone"
SIGNATURE = "274c6af5cda19f05cb0ba6b0c67a9bd72e0a9e6da346783836e71ce0af837f2c"


def read_snapshot(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SIGNATURE:
        raise ValueError(f"standalone measurements changed: {path}")
    return json.loads(raw)


DATA = read_snapshot(DIRECTORY / "measurements.json")
ROWS = DATA["entries"]
ARCHIVE_BASE = dict(m00_base="p15_next_a", m03_unroll="m00_base", wgmma_wide="m03_unroll",
                    m07_ss="wgmma_wide", m08_stream="m07_ss")


def capture(n):
    from mainline_report import Capture
    c = Capture.__new__(Capture)
    row = ROWS[n]
    c.name = n
    c.src = path_for("experiments" if n in PLAN["experiments"] else "humming", n)
    verify_source(c.src)
    driver.require_archive(c.src, row["source"])
    if driver.verified(c.src)["sass"] != row["sass"] or row["sass"] == row["old_sass"]:
        raise ValueError(f"standalone source or SASS mismatch: {n}")
    c.runs = row["runs"][row["batch"]]
    raw = row["counters"]
    c.counters = {k: {"value": v, "unit": DATA["units"][k]} for k, v in raw.items()}
    keys = {k: raw.get(k) for k in PRESET}
    keys["__kernel_name__"] = row["audit"]["kernel"]
    c.meta = dict(keys=keys, audit=row["audit"])
    c.compute()
    return c


def evaluate(batch, x, y, data=DATA):
    order = data["order"][batch]
    if order.index(x) >= order.index(y):
        raise ValueError(f"unexpected pair order in {batch}: {x} -> {y}")
    cases = {}
    for case in CASES:
        def times(n, tag):
            samples = data["entries"][n]["runs"][batch][tag][case]
            if len(samples["ms"]) != 7 or samples["rel"] > (0 if case == "integer" else .02):
                raise ValueError(f"{n}: invalid samples")
            return [Decimal(str(v)) * 1000 for v in samples["ms"]]
        cases[case] = dict(
            rounds=[dict(parent_ok=True, child_ok=True, parent_us=times(x, t), child_us=times(y, t))
                    for t in TAGS[:2]],
            aa={n: [median(times(n, t)) for t in TAGS[2:]] for n in (x, y)})
    return ADMISSION["evaluate"](dict(parent=x, child=y, cases=cases), {"uniform"}, {"integer"})


class Edge:
    def __init__(self, x, y):
        self.a, self.b = capture(x), capture(y)
        self.batch = ROWS[y]["batch"]
        self.results, decision = evaluate(self.batch, x, y)
        self.g = float(self.results["uniform"][2])
        self.speed = 1 / (1 - self.g)
        self.passed = decision.startswith("主测提速")
        self.status = "初测通过, 未独立复测" if self.passed else decision.split(",")[0]
        self.fresh = None
        if ARCHIVE_BASE.get(y) == x:
            self.confirmation, independent = evaluate("confirm", x, y)
            if not self.passed or not independent.startswith("主测提速"):
                raise ValueError(f"retained edge failed: {x} -> {y}")
            self.fresh = {"G": f"{float(self.confirmation['uniform'][2]):+.5%}"}
            self.status = "独立复测通过"

    def evidence(self):
        lines = [f"### {self.a.src.stem} -> {self.b.src.stem}", "",
                 f"{self.status}. 配对加速比 {self.speed:.4f}x.", "",
                 "| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        batches = [(self.batch, self.results)]
        if self.fresh:
            batches.append(("confirm", self.confirmation))
        for batch, results in batches:
            for case in ("uniform", "integer"):
                times, (f, r), g, noise, _ = results[case]
                a, b, c, d = map(float, times)
                threshold = f"{float(ADMISSION['mainline_threshold'](noise)):.5%}" if case == "uniform" else "-"
                lines.append(f"| {batch} | {case} | {a:.3f} / {b:.3f} | {c:.3f} / {d:.3f} | "
                             f"{float(f):+.5%} / {float(r):+.5%} | {float(g):+.5%} | {float(noise):.5%} | {threshold} |")
        return lines + [""]


def proof(c):
    row = ROWS[c.name]
    return [f"[单文件采样说明](../standalone/README.md) / [批均值与计数](../standalone/measurements.json). "
            f"当前入口 `{kernel_name(c.src)}`, 采集 ID `{c.name}`, 计时 `{row['batch']}`, NCU `{row['profile']}/{c.name}.ncu-rep`. "
            f"KDA 118/123 有效, 原始 {row['audit']['raw_count']} 项. "
            f"`{c.peak_key}` = {c.ops:g} FLOP/SM/周期.", "",
            f"目标函数静态 SASS 为 {row['static']}.", "",
            f"- 提取前源码 SHA-256 `{row['source']}`",
            f"- 当前 .cu SHA-256 `{driver.digest(c.src)}`, 公共头见[迁移清单](../../../tools/driver_manifest.json)",
            f"- 采样源码 SHA-256 `{row['compiled'][row['batch']]}`",
            f"- 提取前后目标指令编码 SHA-256 均为 `{row['sass']}`",
            f"- 改写前模板版目标指令编码 SHA-256 `{row['old_sass']}`", ""]


def experiment(track, n, spec):
    from mainline_report import details
    c = capture(n)
    folder = PAGES[n].parent
    link = lambda k: f"[{PAGES[k].stem}]({relpath(PAGES[k], folder)})" if k != "-" else "-"
    parent = spec["parent"]
    edge = Edge(parent, n) if parent != "-" else None
    change = header(c.src).change
    src = relpath(c.src, folder)
    upstream = UPSTREAM["humming"] + spec["source"].replace(":", "#L")
    page = [f"# {n} / {change}", "", f"[源码]({src}) / [思路来源]({upstream}) / [实验索引](README.md)", "",
            f"H20-3e, FP16 4096x8192x8192. 均匀随机 {c.us:.1f} us, {c.tf:.2f} TFLOP/s, "
            f"最大相对 L2 误差 {c.rel:.6f}, 整数逐项相等. 直接基线 {link(parent)}.", "",
            spec["mechanism"] + ".", ""]
    if n == "c02_no_wide":
        page += ["缩小 warp 分块后增加到两个 warpgroup, 同时启用组内写回屏障. 本对照不能单独归因于分块.", ""]
    timing, gain, decision = "-", "-", "起点"
    if edge:
        timing = " / ".join(f"{float(x):+.2%}" for x in edge.results["uniform"][1])
        gain, decision = f"{edge.g:+.3%}", edge.status
        page += edge.evidence()
        if n == "h09_roles":
            page += ["此步两端都在 reg 批重新计时. h08 自身页面用 restore 批, 下表的 NCU 数据分别来自各自的独立采样.", ""]
        page += [f"| [指标口径](../../../mainline/report/metrics.md) | {parent} | {n} |", "|---|---:|---:|"]
        for key in dict.fromkeys([*spec["signals"], *FIELDS]):
            page.append(f"| {FIELDS[key][0]} | {value(edge.a.raw, key)} | {value(c.raw, key)} |")
        page += [""]
    children = [link(k) for k, v in PLAN[track].items() if v["parent"] == n]
    if children:
        page += ["后续实验 " + " / ".join(children), ""]
    page += [*proof(c), *details(c)]
    save(PAGES[n], page)
    row = f"| {link(n)} | {link(parent)} | [{change}]({src}) | {c.us/1000:.4f} | {timing} |"
    return row + (f" {gain} | 对照 |" if track == "humming" else "") + f" {decision} |"


def build(track):
    plan = PLAN[track]
    verify_sources(inventory(track), plan)
    rows = {}
    for n, spec in plan.items():
        if n in HISTORY:
            render(n)
        else:
            rows[n] = experiment(track, n, spec)
    if track == "humming":
        render("wgmma_wide")
    lines = INDEX[track].read_text().splitlines()
    save_index(track, lines[:next(i for i, line in enumerate(lines) if line.startswith("| ["))], rows)


def options(c, specs, combo=False):
    from mainline_report import LABELS, name_of, source
    folder = PAGES[c.name].parent
    rows, lines, pairs = [], [], []
    for letter, child, option in specs:
        pair = Edge(c.name, child)
        pairs.append(pair)
        b = pair.b
        title, anchor, obs, why, how, keys = option
        place = source(c.name, "humming", folder, anchor)
        if child == "m01_flat":
            pack = source(c.name, "humming", folder, "void pack_b(")
            how = f"在 [pack_b]({pack}) 中按 [K/8, N, 8] 预排 B (计时外), 同步调整 [B 取址]({place}) (计时内). " + how
        else:
            how = f"对照[本版代码]({place}), " + how
        lines += ["", f"### {letter}. {title}", "", "**观察** " + obs.format(**c.values),
                  "", "**分析** " + why, "", "**策略** " + how, "",
                  f"基线 `{name_of(c.name)}` / {letter} `{name_of(child)}`", "",
                  "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |", "|---|---:|---:|"]
        for key in keys:
            lines.append(f"| {LABELS[key]} | {c.values[key]} | {b.values[key]} |")
        rows.append(f"| {letter} | [{name_of(child)}]({relpath(b.src, folder)}) | {b.us:.1f} | "
                    f"{pair.speed:.3f}x | {pair.g:+.3%} | {pair.status} |")
    lines += ["", "### " + ("组合" if combo else "实测") + "结果", "",
              "| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 节时 G | 判定 |",
              "|---|---|---:|---:|---:|---|", *rows]
    return lines, pairs


COMBOS = [
    ("A+B", "m05_cta", (
        "常驻 + 宽 CTA", "constexpr int BM =",
        "SM 活跃周期极差 {spread}, L2 命中率 {l2}.",
        "只做常驻仍有尾波. 改变 CTA 形状可以改变相邻任务的 A/B 重用范围, 代价是 B 面板加宽.",
        "将 Grid 改为 156 并将 CTA 改为 64x256, 保持 warp N32.",
        ("spread", "l2", "read", "smem"))),
    ("A+B+C", "m06_warp", (
        "常驻 + 宽 CTA + 宽 warp", "constexpr int BM =",
        "动态 warp 指令 {指令} 百万条, 每线程 {reg} 个寄存器.",
        "常驻配合宽块仍需多个 warp 读取相同 A 片段. 增加 warp N 有机会减少重复工作, 但会增加累加器数量.",
        "以 156 个 CTA 循环计算 64x256 输出块, 每 warp 负责 64x64, 保留 HMMA.",
        ("指令", "reg", "occupancy", "hm"))),
    ("B+C+D", "wgmma_wide", (
        "宽 CTA + 宽 warp + WGMMA SS", "HMMA16816(reg",
        "HMMA 利用率 {hm}, 计算管线限流 {math}.",
        "单个 warp 的矩阵路径已接近持续峰值. 64x256 块配合 warp N64 可让四个 warp 共用两个描述符, 代价是组内协作与同步.",
        "保持 Grid 2048, 同时调整两级分块和矩阵指令. 用 WGMMA 提交和等待协议保护共享数据.",
        ("hm", "wg", "reg", "occupancy", "barrier"))),
]


def archived_edge(x, y):
    if (x, y) == FAILED_PREPACK:
        from transition import FailedPrepack
        return FailedPrepack()
    return Edge(x, y)


def render(n):
    from mainline_lessons import LESSONS, CANDIDATES, WGMMA_OPTION
    from mainline_report import RECORDS, details, performance, delta, name_of
    c = capture(n)
    folder = PAGES[n].parent
    plan = PLAN["humming"]
    parent = ARCHIVE_BASE[n] if n in ARCHIVE_BASE else plan[n]["parent"]
    previous = archived_edge(parent, n) if parent != "-" else None
    failed_control = (parent, n) == FAILED_PREPACK
    if failed_control:
        c = previous.b
    lesson = LESSONS[n]
    page = performance(c, lesson, previous, "humming")
    info = f"[独立 CUDA 版]({relpath(DIRECTORY / 'README.md', folder)})重新编译并采样. "
    if failed_control:
        info = (f"**失败实验** 以 `next_a` 为基线, 同卡实测节时 {previous.g:+.5%}, 新输入复测 {previous.fresh['G']}. "
                "小整数保护组也回退. 仅计 GEMM, 不计 B 预排. 该多变量改写已撤出主线. "
                "[正逆序和 A/A](../mainline/mma_prepacked.md).")
    elif previous:
        info += f"本步节时 {previous.g:+.5%}. "
        if previous.fresh:
            info += f"新输入独立复测节时 {previous.fresh['G']}, 通过."
        else:
            info += f"直接基线初测判定为 {previous.status}."
    if n not in MAINLINE:
        info += " **归档原因** 预排分支超过本轮独立变量上限或未过线. 本页加速比仅对应页首配对基线. 现行路线与候选比较见 [next_a 重选](../reselection/README.md)."
    page[6:6] = [info.rstrip(), ""]
    if previous:
        page += ["", *delta(previous, lesson)]
    if failed_control:
        page += ["", "**计时范围** 上表两版耗时和吞吐来自本次同卡配对, NCU 复用各自指令编码一致的归档. "
                 "下方候选和下一步均使用独立版 cp 批次, 该批本版耗时 "
                 f"{capture(n).us:.1f} us. 各步 G 只在本步同批计算."]
    children = [k for k, row in plan.items() if row["parent"] == n and k != "c02_no_wide"]
    if n == "wgmma_wide":
        children = ["m07_ss"]
    specs = [(chr(65 + i), k, CANDIDATES[k]) for i, k in enumerate(children)]
    page += ["", "## 2. 贪心优化", ""]
    if n == "wgmma_wide":
        option = list(CANDIDATES["m04_persistent"])
        option[2] = "2048 个 CTA 分给 78 个 SM, SM 活跃周期极差为 {spread}, HGMMA 利用率 {wg}."
        option[5] = ("spread", "wg", "occupancy", "指令")
        specs = [("A", "m07_ss", option)]
    if n in ("m04_persistent", "m05_cta"):
        k = "c03_square" if n == "m04_persistent" else "c02_no_wide"
        specs.append(("B", k, WGMMA_OPTION))
        page += [f"A 为单项. B 为额外同批对照, 原始直接基线为 `{plan[k]['parent']}`. "
                 "B 同时改了指令与组内写回, 仅用于解释路径, 不将组合收益归给单一变量."]
    else:
        page += [f"列出 {len(specs)} 个可由本轮直接配对的单项. 耗时与加速比口径同上."]
    lines, pairs = options(c, specs)
    page += lines
    if n == "m03_unroll":
        if pairs[0].passed:
            raise ValueError("review combination policy after a successful single change")
        page += ["", "**选择** 单独常驻使耗时增加, 转看已有的同批组合.", "",
                 "## 3. 协同优化", "", "A 常驻, B 宽 CTA, C 宽 warp, D WGMMA SS. 每组直接对本版计时, 不相加单项节时."]
        lines, extra = options(c, COMBOS, True)
        pairs.extend(extra)
        page += lines + ["", "**选择** 历史选择为 B+C+D. 其计算代码与 [c01_no_grid](../controls/c01_no_grid.md) 一致, "
                         "这里独立编译 wgmma_wide 并复测. 下一步才只改变常驻调度."]
    elif n == "m00_base":
        page += ["", "**选择** B 预排单项在新实现中已过初测线. 历史路线使用既定三项整步, "
                 "不把旧版的筛选结论用于新实现. 分步见 [B 预排](../intermediate/18_flat_b.md)."]
    elif n == "m07_ss":
        page += ["", "**选择** Stream-K 通过两轮准入. [c02_no_wide](../controls/c02_no_wide.md) "
                 "同时改变 warp 分块与组内写回, 不计入单项."]
    elif n == "m08_stream":
        page += ["", "**选择** A 到 F 没有单项通过. 本轮未采集同基线组合. "
                 "[旧模板版的方形 Stream-K](../mainline/validation.md) 相对当时终点节时 0.63570%, "
                 "该结果只作历史记录. 该分支已归档."]
    elif n not in MAINLINE:
        page += ["", "**选择** 本页保留直接对照, 不重新排序主线. " + f"A 判定为{pairs[0].status}."]
    for target, baseline in ARCHIVE_BASE.items():
        if n == baseline:
            step = Edge(n, target)
            if target not in [p.b.name for p in pairs]:
                pairs.append(step)
            page += ["", f"**历史分支** [{name_of(target)}]({name_of(target)}.md) 对本版节时 {step.g:+.5%}, "
                     f"加速 {step.speed:.3f}x, 仅用于解释原分支."]
    record = RECORDS / PAGES[n].name
    page += ["", f"[计时证据与代码指纹]({relpath(record, folder)})", "",
             f"## {4 if n == 'm03_unroll' else 3}. NCU 详细指标", "", *details(c)]
    save(PAGES[n], page)
    lines = [f"# {name_of(n)} / 单文件复测", "", f"[报告]({relpath(PAGES[n], RECORDS)}) / [源码]({relpath(c.src, RECORDS)})",
             "", *proof(c)]
    if failed_control:
        lines[4:4] = [
            "## 失败实验实测", "",
            "[计时原始批均值](transition.json) / [复测脚本](../../../tools/transition.sh) / [校验与复算](../../../tools/transition.py)", "",
            "两版均为公共驱动提取前的源码, H20-3e 同一张卡, CUDA 12.8.93. primary 用原种子 0x12345678 和 0x9abcdef0, "
            "confirm 仅替换为 0x51ab03f7 和 0xc26ed941 后重编. 两轮均核对整数逐项相等、随机相对 L2 不超过 0.02. "
            "不含输入生成、B 预排、参考和校验. 每序预热 5 次, 7 批各 3 次. 每版另跑两序 A/A, "
            "取两版各自 A/A 中位数之比偏离 1 的最大值为 N.", "",
            "每版原输入与新输入的目标指令分别与其 NCU 归档一致. 下方 cp 批仅用于后续候选和下一步比较. "
            "原始日志见 `codex-output/fp16-transition-KmSwZZ2P/timing/{primary,confirm}/`.", "",
            *previous.evidence(), "## 独立版采样与后续比较", ""]
    for pair in ([previous] if previous and not failed_control else []) + pairs:
        lines += pair.evidence()
    lines += ["[原始筛选与复测](validation.md)仅对应改写前的模板版. 完整历史报告和代码见单文件采样说明中的 before 目录."]
    save(record, lines)
