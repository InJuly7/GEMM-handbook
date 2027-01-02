"""Recompute the post-next_a search from pinned, per-launch evidence."""
from hashlib import sha256
import json
import driver
from os.path import relpath
from pathlib import Path

from kda_details import LABELS as PRESET
from lineage import BASE, MAINLINE, ROUTE_BASE
from mainline_lessons import CANDIDATES, LESSONS
from report import PAGES, save
from standalone_report import Edge as RecordedEdge, evaluate

DIRECTORY = BASE / "experiments/report/reselection"
SIGNATURE = "2fd113bb5a4b81c5239eb19e89f183e63b0e11a4d6142b1485d78eea10d02b6c"
START = "p15_next_a"
STEPS = {"wgmma_panel": ("combo", "fresh"), "grid_312": ("schedule", "order"),
         "stream_64": ("limits", "limits2")}


def read_snapshot(path, signature=SIGNATURE):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != signature:
        raise ValueError("reselection measurements changed")
    return json.loads(raw)


DATA = read_snapshot(DIRECTORY / "measurements.json")
ROWS = DATA["entries"]
REVIEW = read_snapshot(DIRECTORY / "review.json",
                       "6bc18fce1ceb49f5db6e72634e42eca87e034c2c618e3e2e3d4bd84ddc41a452")
DATA["order"].update(REVIEW["order"])
for key, retest in REVIEW["entries"].items():
    for field in ("runs", "compiled"):
        ROWS[key][field].update(retest[field])


def capture(n, batch=None):
    from mainline_report import Capture
    row = ROWS[n]
    c = Capture.__new__(Capture)
    c.name = n
    c.src = Path(row["file"])
    driver.require_archive(c.src, row.get("patch", row["source"]))
    binding = driver.verified(c.src)
    if (binding.get("old_source", binding["before"]) != row["source"]
            or binding.get("sass") != row["sass"]):
        raise ValueError(f"{n}: changed source or patch")
    if n in MAINLINE and c.src != MAINLINE[n]:
        raise ValueError(f"{n}: wrong route source")
    c.runs = row["runs"][batch or STEPS[n][0]]
    c.counters = {k: dict(value=v, unit=DATA["units"][k]) for k, v in row["counters"].items()}
    keys = {k: row["counters"].get(k) for k in PRESET}
    keys["__kernel_name__"] = row["audit"]["kernel"]
    c.meta = dict(keys=keys, audit=row["audit"])
    c.compute()
    return c


class Edge(RecordedEdge):
    def __init__(self, x, y, batch, confirm=None):
        self.batch = batch
        self.a, self.b = capture(x, batch), capture(y, batch)
        self.results, decision = evaluate(batch, x, y, DATA)
        self.g = float(self.results["uniform"][2])
        self.speed = 1 / (1 - self.g)
        self.passed = decision.startswith("主测提速")
        self.confirmed = False
        self.status = decision.split(",")[0]
        self.fresh = None
        if confirm:
            for n in (x, y):
                row = ROWS[n]
                if row["compiled"][batch] == row["compiled"][confirm]:
                    raise ValueError(f"{n}: repeated input")
            self.confirmation, decision = evaluate(confirm, x, y, DATA)
            self.confirmed = decision.startswith("主测提速")
            self.fresh = {"G": f"{float(self.confirmation['uniform'][2]):+.5%}"}
            self.status = "两轮过线" if self.passed and self.confirmed else "未通过两轮"
            self.confirm = confirm

    def evidence(self):
        return [line.replace("| confirm |", f"| {self.confirm} |") if self.fresh else line
                for line in super().evidence()]


def selected(n):
    edge = Edge(ROUTE_BASE[n], n, *STEPS[n])
    if not (edge.passed and edge.confirmed):
        raise ValueError(f"{n}: missing or failed admission")
    return edge


# letter, measured ID, paired timing batch and optional independent retest
SINGLES = {
    START: [(chr(65+i), n, "single", "review" if n == "q09_next_b" else None) for i, n in enumerate(
        ("q06_no_overlap", "q07_slots3", "q09_next_b", "q10_stripe", "q11_scalar_b",
         "panel_b", "unroll_two", "block_b"))],
    "wgmma_panel": [(chr(65+i), n, "schedule", "order" if i < 4 and i else None)
                    for i, n in enumerate(("grid_78", "grid_156", "grid_234", "grid_312", "wg_unroll", "wg_stripe"))],
    "grid_312": [("A", "panel_stream", "limits", None), ("B", "cap_64", "limits", "limits2")],
    "stream_64": [("A", "vote_only", "endpoint", "recheck")],
}
COMBOS = {
    START: [("B+I", "q08_wait1", "single", None), ("F+J", "wgmma_panel", "combo", "fresh"),
            ("H+J", "wgmma_block", "combo", "fresh")],
    "grid_312": [("A+B", "stream_64", "limits", "limits2")],
}
OPTIONS = {
    "panel_b": ("B 共享面板", "HMMA 为 {hm}, B 读冲突 {conflict} 百万次.",
                "补齐到 136 列增加槽大小. 用 XOR 避免额外列, 代价是地址计算.",
                "将 B 存成 16x64 面板并作 128 B swizzle, 保留转置加载.", "smem conflict reg hm"),
    "block_b": ("B 交错块", "共享内存 {smem} KiB, 驻留率 {occupancy}.",
                "按 8x8 交错也能去掉 padding, 但会改变共享访问顺序.",
                "改 B 的共享写入和对应读址, 保持原 MMA.", "smem conflict long hm"),
    "unroll_two": ("展开两次", "动态 warp 指令 {指令} 百万条, 寄存器 {reg}.",
                   "减少循环控制可能缩短发射间隙, 代价是代码体积与寄存器压力.",
                   "只展开 K32 外循环两次.", "指令 reg occupancy hm"),
    "q08_wait1": ("三槽与延迟等待", "屏障等待 {barrier}, 长依赖 {long}.",
                  "允许一组在途需要第三个安全槽, 多占共享内存.",
                  "稳态等待至多一组在途, 尾段排空. 原直接基线是 q07, 此处对 next_a 重配.", "smem long barrier hm"),
    "wg_unroll": ("展开两次", "warp 指令 {指令} 百万条, HGMMA 为 {wg}.",
                  "减少循环控制可能提高发射率, 也可能增大代码.",
                  "展开 K32 外循环两次, 复查实际指令量.", "指令 reg wg"),
    "wg_stripe": ("CTA 分条", "L2 命中 {l2}, DRAM 读 {read} GB.",
                  "缩短 B 重用距离, 代价是网格解码.",
                  "沿 N 每 2048 列分条.", "l2 read reg wg"),
    "panel_stream": ("只拆尾波", "SM 极差 {spread}, HGMMA 为 {wg}.",
                     "尾轮只剩 176 块, 切分可均衡工作量, 但部分和及归约增加寄存器和全局流量.",
                     "按 145 个 K32 分段, 末到 CTA 归约. 保留原寄存器约束.", "reg occupancy spread wg long"),
    "cap_64": ("只限制寄存器", "每线程 {reg} 个寄存器, 驻留率 {occupancy}.",
               "当前接近四 CTA 的寄存器预算. 编译约束可能改变调度或引起 spill.",
               "仅将 launch_bounds 设为 (256, 4), 仍按完整块执行.", "reg occupancy local wg"),
    "stream_64": ("拆尾波并限制寄存器", "本版每线程 {reg} 个寄存器, SM 极差 {spread}.",
                  "单拆尾波增至 76 个寄存器, 驻留率降到 30.879%. 需要同时约束资源, 风险是 spill.",
                  "保持 312 个 CTA, 对尾波分段并指定每 SM 至少四个 CTA 的编译预算.", "reg occupancy spread wg local long"),
    "vote_only": ("合并同步", "屏障等待 {barrier}, HGMMA 为 {wg}.",
                  "尾波有两次包围投票的同步, 仅减少尾段开销可能不足以改变整核耗时.",
                  "去掉投票前后两个冗余屏障, 保留部分和写后同步及 CTA 投票.", "barrier spread wg 指令"),
}
for n, layout in (("wgmma_panel", "128 B swizzle 面板"), ("wgmma_block", "8x8 交错块")):
    OPTIONS[n] = (layout + "与 WGMMA SS", "HMMA 已达 {hm}, 每线程 {reg} 个寄存器, 动态指令 {指令} 百万条.",
                  "显式寄存器片段加载仍占资源. 共享描述符可减少发射次数, 代价是 warpgroup 同步.",
                  f"B 改用{layout}, 两个 warpgroup 沿 M 分工, 直接从共享内存发射 SS.", "hm wg 指令 reg occupancy barrier")
for size in (78, 156, 234, 312):
    OPTIONS[f"grid_{size}"] = (f"常驻 {size} 个 CTA", "SM 极差 {spread}, 驻留率 {occupancy}.",
                               "固定工作队列可减少短 CTA 交接, 数量过少会限制并发.",
                               f"按每 SM 平均 {size//78} 个 CTA 启动, 网格步长领取完整块.", "spread occupancy reg long wg")


ANCHORS = {
    "panel_b": "constexpr int LDB", "block_b": "constexpr int LDB", "unroll_two": "i < tiles",
    "q08_wait1": "CP_ASYNC_WAIT_GROUP(0);", "wg_unroll": "i < tiles", "wg_stripe": "const int row",
    "panel_stream": "tile += gridDim.x", "cap_64": "__launch_bounds__", "stream_64": "tile += gridDim.x",
    "vote_only": "__syncthreads_or(",
}
FOCUS = {
    START: "HMMA 达持续峰值的 {hm}, 长依赖只占 {long}. 先检查搬运和显式片段加载是否仍有余量.",
    "wgmma_panel": "SM 活跃周期极差 {spread}, HGMMA 利用率 {wg}. 先减小各 SM 的负载差异.",
    "grid_312": "SM 活跃周期极差降至 {spread}, 最后一轮只有 176 个输出块. 检查尾波及驻留限制.",
    "stream_64": "HGMMA 达 {wg}, 屏障占等待样本的 {barrier}. 只核验尾波同步是否还有收益.",
}


def comparisons(x, specs):
    from mainline_report import LABELS, source
    lines, results = [], []
    for letter, y, batch, confirm in specs:
        edge = Edge(x, y, batch, confirm)
        results.append(edge)
        a, b = edge.a, edge.b
        if y in OPTIONS:
            title, obs, analysis, strategy, keys = OPTIONS[y]
            keys = keys.split()
            marker = ANCHORS.get(y, "HMMA16816(acc" if y.startswith("wgmma_") else "const int row")
        else:
            title, marker, obs, analysis, strategy, keys = CANDIDATES[y]
        place = source(x, "leet", PAGES[x].parent, marker)
        lines += ["", f"### {letter}. {title}", "", "**观察** " + obs.format(**a.values),
                  "", "**分析** " + analysis, "", f"**策略** 对照[本版代码]({place}), " + strategy, "",
                  f"基线 `{a.src.stem}`, 优化版 `{y}`. NCU 独立采集.", "",
                  "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |", "|---|---:|---:|"]
        lines.extend(f"| {LABELS[k]} | {a.values[k]} | {b.values[k]} |" for k in keys)
    heading = "组合结果" if "+" in specs[0][0] else "单项结果"
    lines += ["", f"### {heading}", "", "| 方向 | 源码或补丁 | 批次 | 基线 us | 候选 us | G | 加速比 | 复测 G | 结论 |",
              "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for (letter, y, batch, _), e in zip(specs, results, strict=True):
        url = relpath(e.b.src, PAGES[x].parent)
        fresh = e.fresh["G"] if e.fresh else "-"
        status = "进入主线" if ROUTE_BASE.get(y) == x else e.status
        lines.append(f"| {letter} | [{y}]({url}) | {batch} | {e.a.us:.1f} | {e.b.us:.1f} | "
                     f"{e.g:+.3%} | {e.speed:.4f}x | {fresh} | {status} |")
    return lines


def search(n):
    lines = ["## 2. 贪心优化", "", "以下用本轮同卡实测和新采 NCU. 耗时取正逆两序共 14 批合并中位数, G 和加速比按两序配对. "
             "不同批次不混算. 横线表示未独立复测. 等待占比以全部 PC 样本为分母."]
    cap = capture(n, SINGLES[n][0][2])
    lines += ["", "**当前瓶颈** " + FOCUS[n].format(**cap.values)]
    if n == START:
        lines += ["", "A-E 复测既有对照, F-H 分别检查 B 共享布局和循环展开. 页首及折叠表沿用本版历史采样."]
    lines += comparisons(n, SINGLES[n])
    if n == START:
        lines += ["", "**选择** 八项均未过线. D 提高缓存命中率, 整核节时只有 0.064%. C 首轮换序不稳定, 换输入后两序均回退, 不入选.", "",
                  "## 3. 协同优化", "", "I 表示允许一组拷贝在途, 双槽下不能在消费前保证就绪. "
                  "J 表示 WGMMA SS. 原 B 行跨度 136 个 half, 相邻 K 行相隔 17 个 16 B 向量. "
                  "MN-major 描述符块内只支持 1、2、4 或 8 个向量的间隔, 不能原样保留. "
                  "F 和 H 是两种可独立验证的共享布局. J 的 warpgroup 分工、同步和片段写回随指令布局改变, 不另调 CTA 或 K 分块."]
        lines += comparisons(n, COMBOS[n])
        lines += ["", "**选择** F+J 在合规组合中两轮领先, 进入 [wgmma_panel](wgmma_panel.md). "
                  "撤掉 J 后, combo 同批的 F 和 H 分别回退约 2.16% 和 2.51%. "
                  "仅保留 J 无合法原布局, 不虚构计时.", "",
                  "**旧分支** [mma_prepacked](../../experiments/report/intermediate/mma_prepacked.md) 回退, 已归档. "
                  "consumer_unroll 对本版复测仅节时 0.986%. wgmma_wide 同场略快, 但需要 B 预排并同时改变 CTA、warp 分块、流水和指令, 超出三项. "
                  "不继承旧分支加速比."]
    elif n == "wgmma_panel":
        lines += ["", "**选择** 仅改常驻调度, D 两轮均领先, 进入 [grid_312](grid_312.md). "
                  "C 和 D 只是同一调度参数的不同取值, 不把两者间的小差额单列为一步."]
    elif n == "grid_312":
        lines += ["", "**选择** 单独切分尾波降低驻留率, 只加寄存器约束没有实质收益.", "",
                  "## 3. 协同优化", "", "A 与 B 分别测过, 在同一批次直接对本版测组合."]
        lines += comparisons(n, COMBOS[n])
        lines += ["", "**选择** A+B 两轮通过, 进入 [stream_64](stream_64.md). "
                  "撤掉任一项都不能过线. 仅拆尾波的另一批独立复测也回退超过 21%."]
    else:
        lines += ["", "**选择** A 两轮收益均不足 1%. 旧 stream_k 同场比本版慢约 0.6%-0.8%. "
                  "本轮没有第二个具备独立依据且能与 A 互补的方向, 不扩展组合, 到此停止."]
    return lines + ["", "[实测明细、反向消融和预排分支](../../experiments/report/reselection/README.md)"]


def render(n):
    from mainline_report import RECORDS, performance, delta, details
    e = selected(n)
    c = e.b
    lesson = LESSONS[n]
    page = performance(c, lesson, e, "native")
    page[6:6] = [f"**配对** {e.batch} 节时 {e.g:+.5%}, 换输入重编译后 {e.confirm} 节时 {e.fresh['G']}. "
                 "两轮主测与保护组均通过. 上一版时间取本次配对批, 可能与其自身页面不同.", ""]
    page += ["", *delta(e, lesson), "", *search(n), "",
             f"[计时证据与代码指纹](../../experiments/report/mainline/{n}.md)", "",
             f"## {4 if n in COMBOS else 3}. NCU 详细指标", "", *details(c)]
    save(PAGES[n], page)
    r = ROWS[n]
    save(RECORDS / f"{n}.md", [f"# {n} / 重选实测", "", f"[报告]({relpath(PAGES[n], RECORDS)}) / "
         f"[源码]({relpath(c.src, RECORDS)}) / [双序批均值与计数](../reselection/measurements.json)", "",
         f"NCU `{r['profile']}/{n}.ncu-rep`, KDA 118/123. `{c.peak_key}` 为 {c.ops:g} FLOP/SM/周期.", "",
         f"当前 .cu SHA-256 `{driver.digest(c.src)}`, 提取前源码 SHA-256 `{r['source']}`, 目标指令 SHA-256 `{r['sass']}`. {r['static']}.", "", *e.evidence(),
         "[初测与复测方法、所有候选及消融](../reselection/README.md)"])


def write_evidence():
    lines = ["# next_a 后的重新筛选", "", "[主线](../../../mainline/README.md) / [单项与组合](../../../mainline/report/next_a.md) / "
             "[批均值、编译指纹和 NCU](measurements.json) / [复算](../../../tools/reselection.py)", "",
             "H20-3e, CUDA 12.8.93, sm_90a. 只计 GEMM 与内部归约, 不计输入准备和旧分支的 B 预排. "
             "每批在一张卡上按 order 顺序、逆序各运行一次, 再同样运行两次 A/A. 每次预热 5 次, 7 批各 3 次. "
             "整数逐项相等, 均匀输入相对 cuBLAS FP32 累加的相对 L2 不超过 0.02. "
             "按两序各自中位数计算节时, 取均值 G. N 为两版各自 A/A 逆序与正序中位数之比偏离 1 的最大值. "
             "两序主测均须超过 N, G 至少 max(1%, 2N), 整数保护组任一序不得回退超过其 N. 复测重新判定.", "",
             "初测使用原始种子 0x12345678 和 0x9abcdef0. fresh、order、final、limits2、recheck 使用 0x98acf723 和 0xb80a7341 重编. "
             "另以 [review](review.json) 复核 C, 使用 H20-7 和种子 0x769fe15e、0xab31d806, "
             "日志在 `codex-output/fp16-next-a-review-q54vFHLa/reselect/out/`. "
             "逐一核对每版所有批次的目标 SASS 编码一致. stream_64 在 endpoint 前只修正第二行策略名和注释. "
             "NCU 与计时分开, 原始记录在 `codex-output/fp16-reselect-YOrTcAwz/raw/<批次>/`. "
             "补丁为零行上下文统一差分 (n=0). 从仓库根目录执行 `python3 gemm/fp16/tools/materialize.py panel_b \"$OUT\"` 可同时还原源码和相对路径下的公共头.", "",
             "## 预排分支去向", "",
             "五版移入 [intermediate](../intermediate/README.md). 旧配对只解释各自分支. "
             "即使不计 B 预排成本, mma_prepacked 仍回退. consumer_unroll 对 next_a 在 single 刚过线, "
             "但 combo 与 fresh 均低于 1%. 它还改变了全局 B 布局、缓存策略、流水深度和消费展开.", "",
             "wgmma_wide 在 combo 比 wgmma_panel 略快, 次序交换后 fresh 仍领先约 0.41%. "
             "它把 CTA 从 128x128 改成 64x256, 又改 warp 分块、B 预排、流水和发射方式. "
             "这些变量可分别改变, 即使整步更快也超过三项. wgmma_persistent 与 stream_k 额外改变调度和分工. "
             "现行分支始终直接读 B[K,N]. 不把旧实现当成可入选的单项或三项以内的协同.", "",
             "| 同卡批次 | 基线 | 对照 | 节时 G | 加速比 | 主测与保护判定 |", "|---|---|---|---:|---:|---|"]
    old = {"m00_base", "m03_unroll", "wgmma_wide", "m07_ss", "m08_stream"}
    pairs = []
    for batch, order in DATA["order"].items():
        for y in order[1:]:
            e = Edge(order[0], y, batch)
            pairs.append(e)
            if y in old:
                lines.append(f"| {batch} | {e.a.src.stem} | [{e.b.src.stem}](../intermediate/{e.b.src.stem}.md) | "
                             f"{e.g:+.5%} | {e.speed:.5f}x | {e.status} |")
    lines += ["", "## 同批直接对照", "", "以下每一对都按其真实运行次序选基线, 无跨批拼接. "
              "尾波首次尝试在静态共享内存另放标志, 两组相对误差约 1.31, 整批作废 (raw/tail). "
              "改为 CTA 投票后通过. 只拆尾波在 finish/final 复测, 与限制寄存器的消融在 limits 同场. "
              "尾部 176 块中 43 块两片、133 块三片. 旧 stream_k 对当前终点的差距不到 1%, 不另立一步.", "",
              "| 批次 | 基线 | 候选 | G | 加速比 |", "|---|---|---|---:|---:|"]
    for batch, x, y in (("combo", "wgmma_wide", "wgmma_panel"), ("fresh", "wgmma_panel", "wgmma_wide"),
                        ("combo", "panel_b", "wgmma_panel"), ("combo", "block_b", "wgmma_block"),
                        ("limits", "stream_64", "m08_stream"), ("limits2", "m08_stream", "stream_64"),
                        ("endpoint", "stream_64", "m08_stream"), ("recheck", "stream_64", "m08_stream"),
                        ("endpoint", "stream_64", "vote_only"), ("recheck", "stream_64", "vote_only")):
        e = Edge(x, y, batch)
        pairs.append(e)
        lines.append(f"| {batch} | {x} | {y} | {e.g:+.5%} | {e.speed:.5f}x |")
    lines += ["", "## 批次与原始证据", "", "每张表仅用于本批复算. 上线还需要变量审计、择优与独立复测.", ""]
    for e in pairs:
        lines += e.evidence()
    save(DIRECTORY / "README.md", lines[:-1])
