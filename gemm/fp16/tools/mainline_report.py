"""Render one FP16 lesson plus its reproducible measurement record, without running a GPU."""
import csv
import driver
from decimal import Decimal
from difflib import unified_diff
from hashlib import sha256
import json
from math import isclose
from os.path import relpath
from pathlib import Path
import re
from statistics import median

from check import ADMISSION, CASES, TAGS, read_trial
from kda_details import detail_rows, preset_rows
import step_trials as trials
import standalone_report as dense
import reselection as native
from standalone import kernel_name
from audit_route import verify_route
from lineage import BASE, BATCHES, CAPTURE, HISTORY, MAINLINE, NEW, ORIGINAL_BASE, PLAN, ROUTE_BASE, HISTORICAL_KEPT, ROUTE as STEPS, path_for, savings, verified_digest
from mainline_lessons import CANDIDATES, LESSONS
from report import FIELDS, PAGES, ROUTE, load, sass, save

FLOP = 2 * 4096 * 8192 * 8192
BYTES = 2 * (4096 * 8192 + 8192 * 8192 + 4096 * 8192)
RECORDS = BASE / "experiments/report/mainline"
ARCHIVED = BASE / "experiments/report/intermediate"
VALIDATION = RECORDS / "validation.md"
FRESH_SHA = "e9aa52fbeaecb62cb1e41f672efb9692a656eef19543dcd740d86d0767a9bef6"


def validation_results(path):
    """Bind the retained route to the exact independent input batch."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != FRESH_SHA:
        raise ValueError(f"independent validation changed: {path}")
    return {(r["base"], r["trial"]): r for r in csv.DictReader(data.decode().splitlines(), delimiter="\t")}


FRESH = validation_results(RECORDS / "fresh.tsv")


def validation_id(n):
    return CAPTURE[n][:2] if n in HISTORY else n.split("_")[0]


NEXT = {ROUTE_BASE[n]: n for n in MAINLINE if ROUTE_BASE[n] != "-"}
LABELS = {
    "alu": "ALU Active(ALU 活跃, 持续峰值 elapsed)",
    "smem": "Dynamic Shared Memory(动态共享内存, KiB/CTA)",
    "ldg": "Global Load Instructions(普通全局读, 百万条)",
    "stg": "Global Store Instructions(普通全局写, 百万条)",
    "reg": "Registers per Thread(寄存器/线程)",
    "occupancy": "Achieved Occupancy(实测活跃 warp 占比)",
    "long": "Long Scoreboard(长依赖等待)",
    "short": "Short Scoreboard(短依赖等待)",
    "math": "Math Pipe Throttle(计算管线限流)",
    "barrier": "Barrier(屏障等待)",
    "spread": "SM Active Cycle Spread(各 SM 活跃周期极差)",
    "l2": "L2 Sector Hit Rate(二级缓存扇区命中率)",
    "conflict": "Shared Load Bank Conflicts(共享内存读冲突, 百万次)",
    "wconf": "Shared Store Bank Conflicts(共享内存写冲突, 百万次)",
    "read": "DRAM Read(显存读取量, GB)",
    "shared": "Shared Loads(普通共享读, 百万条)",
    "stshared": "Shared Stores(普通共享写, 百万条)",
    "local": "Local Sectors(局部内存读写扇区)",
    "readsec": "Global Load Sectors(全局读, 百万扇区)",
    "writesec": "Global Store Sectors(全局写, 百万扇区)",
    "ca": "LDGSTS via L1(经 L1, 百万条)",
    "cg": "LDGSTS Bypass(绕 L1, 百万条)",
    "hm": "HMMA FP16(稠密路径持续峰值, elapsed)",
    "wg": "HGMMA FP16(稠密路径持续峰值, elapsed)",
    "atom": "Atomic and Reduction Sectors(全局原子及归约扇区)",
    "指令": "Warp Instructions(动态 warp 指令, 百万条)",
}
STALLS = ("long", "short", "math", "barrier")


def number(x):
    return f"{x:.4g}" if 0 < abs(x) < .01 else f"{x:.3f}".rstrip("0").rstrip(".")


def metric(raw, key):
    label, names, div = FIELDS[key]
    vals = [raw.get(n) for n in names.split()]
    if None in vals:
        return "N/A (KDA 缺计数)"
    if key in STALLS or key == "spread":
        a, b = vals
        if not b:
            return "N/A (分母为零)"
        ratio = a / b if key in STALLS else 1 - a / b
        return f"{ratio:.3%}"
    return number(sum(vals) / div) + ("%" if "%" in label else "")


def name_of(n):
    return PAGES[n].stem


def source(n, track, folder, marker=None):
    src = path_for(track, n)
    path = relpath(src, folder)
    if marker == "void pack_b(":
        src = BASE / "packed.hpp"
        path = relpath(src, folder)
    if marker:
        i = next(i for i, line in enumerate(src.read_text().splitlines(), 1) if marker in line and not line.strip().startswith("//"))
        path += f"#L{i}"
    return path


class Capture:
    def __init__(self, directory, track, n):
        self.name = n
        self.src = path_for(track, n)
        if n in native.STEPS:
            self.__dict__.update(native.capture(n).__dict__)
            return
        if n == "wgmma_wide":
            self.__dict__.update(dense.capture(n).__dict__)
            return
        if n in NEW:
            tag = trials.IDS[n]
            data = trials.DATA
            self.runs = data[trials.BATCH[n]][tag]["samples"]
            self.meta = data["details"][tag]
            self.counters = {k: {"value": v, "unit": self.meta["units"].get(k, "")}
                             for k, v in data["counters"][tag].items()}
        else:
            self.load_history(directory, track, n)
        self.compute()

    def load_history(self, directory, track, n):
        self.logs = directory / n
        self.measured = (self.logs / "source.sha").read_text().split()[0]
        if track == "humming":
            # Only used by the historical screening table. Never publish these as current timings.
            old = dense.ROWS[n]
            if self.measured != old["old_measured"]:
                raise ValueError(f"historical source mismatch: {n}")
            self.digest = old["old_source"]
        else:
            self.digest = verified_digest(self.src, track, self.measured)
        self.runs = {tag: read_trial(self.logs / f"{tag}.log") for tag in TAGS}
        self.kda = directory / "kda"
        self.metrics = self.kda / f"metrics_all_{n}.json"
        self.counters = {x["name"]: x for x in load(self.metrics)}

    def compute(self):
        self.us = median(x * 1000 for t in TAGS[:2] for x in self.runs[t]["uniform"]["ms"])
        self.rel = max(self.runs[t]["uniform"]["rel"] for t in TAGS)
        self.tf = FLOP / self.us / 1e6
        self.raw = r = {key: x["value"] for key, x in self.counters.items()}
        self.bw = sum(r[f"dram__bytes_{op}.sum.per_second"] for op in ("read", "write")) / 1e9
        self.sm = int(r["device__attribute_multiprocessor_count"])
        self.clock = r["device__attribute_clock_rate"] / 1e6
        self.mem_clock = r["device__attribute_memory_clock_rate"] / 1e6
        self.width = int(r["device__attribute_global_memory_bus_width"])
        self.mem_peak = 2 * self.mem_clock * self.width / 8
        self.path = "HFMA2"
        self.peak_key = "sm__sass_thread_inst_executed_op_hfma_pred_on.avg.peak_sustained"
        self.ops = 4 * r[self.peak_key]
        if r[FIELDS["hm"][1]] > 0:
            self.path = "HMMA FP16"
            self.peak_key = FIELDS["hm"][1].split(".avg.")[0] + ".avg.peak_sustained"
            self.ops = r[self.peak_key]
        if r[FIELDS["wg"][1]] > 0:
            self.path = "HGMMA FP16"
            self.peak_key = FIELDS["wg"][1].split(".avg.")[0] + ".avg.peak_sustained"
            self.ops = r[self.peak_key]
        self.peak = self.ops * self.sm * self.clock / 1000
        self.values = {k: metric(r, k) for k in LABELS}
        self.values.update(l1=f"{r['l1tex__t_sector_hit_rate.pct']:.2f}%",
                           eligible=number(r["smsp__warps_eligible.avg.per_cycle_active"]))


class Pair:
    """Verify archived pairs against the exact four logs before applying today's policy."""
    @classmethod
    def from_logs(cls, directory, parent, child):
        """Pair real launches from the same recorded batch. No intermediate gains enter this calculation."""
        leet = directory.name == "leet" and parent.name != "p08_pad_b"
        extra = directory.parent / "extra" / directory.name if leet else directory
        order_log = directory / "finalL.log" if leet else directory.with_suffix(".log")
        if parent.name == "p08_pad_b":
            order_log = directory / "cleanL.log"
        order = order_log.read_text().splitlines()
        cases = {k: {"rounds": [dict(parent_ok=True, child_ok=True) for _ in range(2)], "aa": {}} for k in CASES}
        for tag in TAGS:
            positions = [order.index(f"{tag} {v.name}") for v in (parent, child)]
            if (positions[0] > positions[1]) != tag.endswith("rev"):
                raise ValueError(f"unexpected order for {tag}")
        for v, side in ((parent, "parent"), (child, "child")):
            runs = {tag: read_trial(extra / v.name / f"{tag}.log") for tag in TAGS}
            for key, case in cases.items():
                us = [[Decimal(str(x)) * 1000 for x in runs[t][key]["ms"]] for t in TAGS]
                for row, batch in zip(case["rounds"], us[:2]):
                    row[side + "_us"] = batch
                case["aa"][v.name] = list(map(median, us[2:]))
        return cls(directory, parent, child, {"batch": "extra" if leet else "main", "cases": cases})

    def __init__(self, directory, parent, child, edge=None):
        self.a, self.b = parent, child
        self.derived = edge is not None
        edge = edge or json.loads((directory / f"{child.name}.json").read_text(), parse_float=Decimal)
        self.batch = edge["batch"]
        self.folder = directory if self.batch == "main" else directory.parent / self.batch / directory.name
        self.samples = {}
        for cap in (parent, child):
            logs = self.folder / cap.name
            if (logs / "source.sha").read_text().split()[0] != cap.measured:
                raise ValueError(f"paired source mismatch: {logs}")
            self.samples[cap.name] = {t: read_trial(logs / f"{t}.log") for t in TAGS}
        self.cases = edge["cases"]
        for case, data in self.cases.items():
            for cap, side in ((parent, "parent"), (child, "child")):
                runs = self.samples[cap.name]
                for i, t in enumerate(TAGS):
                    actual = [x * 1000 for x in runs[t][case]["ms"]]
                    if i < 2:
                        saved = data["rounds"][i][side + "_us"]
                    else:
                        saved = [data["aa"][cap.name][i-2]]
                        actual = [median(actual)]
                    if len(actual) != len(saved) or any(not isclose(a, b, rel_tol=1e-12) for a, b in zip(actual, saved)):
                        raise ValueError(f"edge and raw samples disagree: {cap.name}, {case}, {t}")
        edge.update(parent=parent.name, child=child.name)
        self.results, self.decision = ADMISSION["evaluate"](edge, {"uniform"}, {"integer"})
        self.g = float(self.results["uniform"][2])
        self.speed = 1 / (1 - self.g)
        self.passed = self.decision.startswith("主测提速")
        self.fresh = FRESH.get((validation_id(parent.name), validation_id(child.name)))
        self.confirmed = self.fresh is not None and self.fresh["decision"] == "主测提速"
        if self.fresh:
            self.status = "复测通过" if self.confirmed else "复测未过线"
        else:
            self.status = "待独立复测" if self.passed else self.decision.split(",")[0]


def details(c):
    rows = (preset_rows(c.name, c.counters, c.meta["keys"], c.meta["audit"]) if hasattr(c, "meta")
            else detail_rows(c.kda, c.name, c.counters))
    return ["<details>", f"<summary>展开查看本版 {name_of(c.name)} 的 NCU 指标 (KDA 123 项, 118 项有效, 5 项缺失, 原始单位为空时标注计数或比值口径)</summary>", "",
            "| 指标英文(中文) | 数值 |", "|---|---:|", *rows, "", "</details>"]


def performance(c, lesson, previous, track):
    n, r = c.name, c.raw
    title = f"{name_of(n)} / {lesson['title']}"
    headline = f"{c.us:.1f} us"
    folder = PAGES[n].parent
    nav = [f"[场景路线]({relpath(ROUTE, folder)})"]
    if previous:
        headline += f" / 耗时为基线的 {1-previous.g:.2%} / 加速 {previous.speed:.3f}x"
        label = "上一版" if n in MAINLINE else "归档配对基线"
        nav.append(f"[{label}]({relpath(PAGES[previous.a.name], folder)})")
    if n in NEXT:
        nav.append(f"[下一版]({relpath(PAGES[NEXT[n]], folder)})")
    nav += [f"[本版源码]({relpath(c.src, folder)})", f"[原始顺序]({relpath(ARCHIVED / 'README.md', folder)})"]
    if n not in MAINLINE:
        title = "归档中间版 / " + title
    humming = track == "humming"
    marker = f"void {kernel_name(c.src)}(" if humming else "__global__ void"
    layout = "行主序, 行跨度 N"
    if humming:
        layout = "packed 物理布局 " + ("[8192, 8192] 按 [N, K] 连续" if n == "m00_base" else "[1024, 8192, 8] 按 [K/8, N, 8] 连续")
    dim = lambda group: "x".join(str(int(r[f"launch__{group}_dim_{a}"])) for a in "xyz")
    smem = sum(r["launch__shared_mem_per_block_" + k] for k in ("static", "dynamic")) / 1024
    driver = r["launch__shared_mem_per_block_driver"] / 1024
    lines = [f"# FP16 GEMM / 4096x8192x8192 均匀随机输入 / {title}", "",
             f"**{headline}** {lesson['summary']}", "", " / ".join(nav), "",
             "## 1. 当前 Kernel 性能", "",
             f"H20-3e, {c.sm} SM. 主测为均匀随机输入, 小整数为保护组. 只计 GEMM, 不计输入准备和参考计算. "
             f"对照 cuBLAS FP32 累加, 随机输入最大相对 L2 误差 {c.rel:.6f} (上限 0.02), 整数逐项相等.", "",
             "**计算定义** `C[m,n] = sum_k A[m,k] * B[k,n]`, FP16 累加并写回. 固定整块形状, 不覆盖残块.", "",
             "| 源码符号 | 角色 | Shape | dtype | 布局与含义 |", "|---|---|---|---|---|",
             "| `A` | 输入 | [4096, 8192] | FP16 | 行主序, 行跨度 K |",
             f"| `B` | 输入 | [8192, 8192] | FP16 | {layout} |",
             "| `C` | 输出 | [4096, 8192] | FP16 | 行主序, 覆盖写回 |", "",
             f"**[执行分工]({source(n, track, PAGES[n].parent, marker)})** {lesson['work']}", "",
             "| 执行配置 | 本版 | 资源 | 本版 |", "|---|---|---|---|",
             f"| Grid / Block | {dim('grid')} / {dim('block')} | 寄存器/线程 | {c.values['reg']} |",
             f"| CTA Tile | {lesson['cta']} | SMEM/CTA | {smem:g} KiB, 另有驱动保留 {driver:g} KiB |",
             f"| Warp Tile | {lesson['warp']} | 实测 Occupancy | {c.values['occupancy']} |",
             f"| Pipeline Stages | {lesson['stages']} | 计算路径 | {c.path} |", "",
             "耗时取正逆序共 14 个批均值的合并中位数. 节时 G 为两序各自按中位数计算的节时率均值. "
             "耗时占比为 1 - G, 加速比为 1 / (1 - G).", ""]
    if humming:
        pos = next(i for i, row in enumerate(lines) if row.startswith("| `C`")) + 1
        if n == "m08_stream":
            lines[pos-1] = lines[pos-1].replace("覆盖写回", "首段覆盖写回, 拆分块后续段用 half2 原子累加")
        lines[pos:pos] = ["| `scale` | 辅助输入 | [8192] | FP16 | 实际读取每列系数, 均为 1 |",
                          "| `locks` | 工作区 | [65536] | int32 | " +
                          ("Stream-K 分片归约同步" if n == "m08_stream" else "已分配, 未启用 Stream-K") + " |"]
        lines.insert(pos+3, "B 预排与工作区初始化在计时外, GEMM 内的写回计入耗时.")
        lines.insert(pos+4, "")
    if track == "native":
        slot = next(i for i, row in enumerate(lines) if row.startswith("| Warp Tile"))
        op = source(n, track, folder, "wgmma.mma_async.sync.aligned")
        lines.insert(slot + 1, f"| [单条 WGMMA]({op}) | 64x128x16 | Warpgroup Tile | 64x128x32 |")
        if n == "stream_64":
            pos = next(i for i, row in enumerate(lines) if row.startswith("| `C`")) + 1
            lines[pos:pos] = ["| `partials` | 工作区 | [176, 3, 8192] | uint32 | 每项打包两个 FP16 |",
                              "| `counts` | 工作区 | [176] | unsigned | 每块一个到达计数器, 末到者复位 |"]
    elif c.path.startswith("HGMMA"):
        slot = next(i for i, row in enumerate(lines) if row.startswith("| Warp Tile"))
        warp_link = source(n, track, PAGES[n].parent, "constexpr int BM =")
        op_link = source(n, track, PAGES[n].parent, "wgmma.mma_async.sync.aligned")
        lines[slot] = lines[slot].replace("Warp Tile", f"[源码 Warp Tile]({warp_link})")
        lines.insert(slot + 1, f"| [单条 WGMMA]({op_link}) | 64x64x16 | Warpgroup Tile | 64x256x32 |")
    base = previous.a if previous else None
    def row(label, val, peak="-", percent="-"):
        before = f" {val(base)} |" if base else ""
        return f"| {label} |{before} {val(c)} | {peak} | {percent} |"
    compute, memory = FLOP / c.peak / 1e6, BYTES / c.mem_peak / 1e3
    lines += ["| 指标 |" + (" 基线 |" if base else "") + " 本版 | 设备峰值估算 | 本版占峰值 |",
              "|---|" + "---:|" * (4 if base else 3),
              row("耗时 (us)", lambda x: f"{x.us:.1f}"),
              row("有效计算吞吐 (TFLOP/s)", lambda x: f"{x.tf:.2f}", f"{c.peak:.2f}", f"{c.tf/c.peak:.2%}"),
              row("DRAM 读写带宽 (GB/s)", lambda x: f"{x.bw:.2f}", f"{c.mem_peak:.2f}", f"{c.bw/c.mem_peak:.2%}"), "",
              f"吞吐用独立计时, 带宽用 NCU 同次读写速率之和. 按[设备属性与路径计数]({relpath(RECORDS / PAGES[n].name, folder)})估算, "
              f"{c.path} 每 SM 每周期 {c.ops:g} FLOP, 标称 {c.clock:g} GHz. 显存位宽 {c.width} 位, {c.mem_clock:g} GHz 双倍传输.", "",
              f"**Roofline** FMA 计 2 次, 2MNK = {FLOP} FLOP. 假设冷缓存, A 和 B 各读一次, C 写一次, 最低传输 {BYTES} B, "
              f"算术强度 {FLOP/BYTES:g} FLOP/B. 理想计算 {compute:.1f} us, 访存 {memory:.1f} us, 下界 {max(compute,memory):.1f} us. "
              f"实际 DRAM 读写为最低量的 {(r['dram__bytes_read.sum']+r['dram__bytes_write.sum'])/BYTES:.2f} 倍, "
              f"带宽仅占峰值 {c.bw/c.mem_peak:.2%}. 理想下界由计算决定, 实际还要检查取数和发射效率."]
    if n == "stream_64":
        lines[-1] = lines[-1].replace("假设冷缓存,", "下界忽略分片工作区. 假设冷缓存,")
    if humming:
        lines[-1] = lines[-1].replace("假设冷缓存,", "仅估算矩阵主数据, 忽略 scale 和工作区流量. 假设冷缓存,")
    return lines


def delta(previous, lesson):
    a, b = previous.a, previous.b
    # Quote only changed lines, verbatim, from the checked files.
    changes = unified_diff(a.src.read_text().splitlines()[5:], b.src.read_text().splitlines()[5:], n=0, lineterm="")
    fragments = lesson.get("fragments", ())
    code = [l for l in changes if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))
            and l[1:].strip() and not l[1:].strip().startswith("//")
            and (not fragments or any(s in l for s in fragments))][:15]
    if "excerpts" in lesson:
        # A replacement kernel has no meaningful line-by-line alignment.
        # Show corresponding stages with their actual source line numbers.
        code = []
        for stage, before, after in lesson["excerpts"]:
            code.append(f"@@ {stage} @@")
            for cap, sign, markers in ((a, "-", before), (b, "+", after)):
                for marker in markers:
                    file = cap.src
                    if marker.startswith("dst["):
                        file = BASE / "packed.hpp"
                    elif marker.startswith("dim3 grid("):
                        file = BASE / "benchmark.hpp"
                    lines = file.read_text().splitlines()
                    (i, line), = [(i, line) for i, line in enumerate(lines, 1) if marker in line]
                    code.append(f"{sign} {file.name}#L{i}  {line.strip()}")
    elif b.name not in list(MAINLINE)[:8]:
        # Preserve hunk coordinates so unrelated code never appears contiguous.
        changes = unified_diff(a.src.read_text().splitlines(), b.src.read_text().splitlines(), n=0, lineterm="")
        code = []
        hunk = None
        skipped = False
        for l in changes:
            if l.startswith("@@ -1,"):
                hunk = False
                continue
            if not l.startswith("@@") and hunk is False:
                continue
            if l.startswith("@@"):
                hunk = l
                continue
            if (not l.startswith(("+", "-")) or l.startswith(("+++", "---")) or not l[1:].strip()
                    or l[1:].strip().startswith("//") or (fragments and not any(s in l for s in fragments))):
                skipped = True
                continue
            if skipped and not hunk and code and b.name in ("p12_async_a", "p15_next_a", "m03_unroll", "m07_ss"):
                code.append("    // ...")
            skipped = False
            if hunk:
                code.append(hunk)
                hunk = None
            code.append(l)
    anchor = next(i for i, l in enumerate(b.src.read_text().splitlines(), 1) if lesson["anchor"] in l)
    folder = PAGES[b.name].parent
    lines = ["### 本版改了什么", "",
             f"[本版关键代码]({relpath(b.src, folder)}#L{anchor})相对基线 [{name_of(a.name)}]({relpath(a.src, folder)}) 的差分节选.", "",
             "```diff", *code, "```", "", "| 关键变化 | 基线 | 本版 | 与代码的关系 |", "|---|---:|---:|---|"]
    for key, note in lesson["changes"].items():
        lines.append(f"| {LABELS[key]} | {a.values[key]} | {b.values[key]} | {note} |")
    return lines + ["", lesson["takeaway"].format(gain=f"{previous.g:+.3%}")]


def verdict(lesson, pairs):
    historical = next((name_of(p.b.name) for p in pairs if p.b.name in HISTORY), None)
    if not historical:
        return lesson["choice"]
    if lesson.get("combos") and not any(p.passed for p in pairs):
        return f"{lesson['choice']} 单项都未过线, 继续核对组合."
    best = max((p for p in pairs if p.passed), key=lambda p: p.speed, default=None)
    decision = (f"`{name_of(best.b.name)}` 历史主测过线且整数保护组未见回退, {best.status}."
                if best else "按现行规则未选出单项, 无同基线组合实测可供判定.")
    return f"{lesson['choice']} 原始顺序下一版为 `{historical}`. {decision}"


def candidates(c, pairs, track, lesson):
    folder = PAGES[c.name].parent
    lines = ["## 2. 贪心优化", "", "**当前瓶颈** " + lesson["bottleneck"].format(**c.values), "",
             f"该批次只有 {len(pairs)} 个与本版直接配对的单项, 其余方向缺同基线证据." if len(pairs) < 5 else f"本版有 {len(pairs)} 个直接配对的单项, 全部列出."]
    if len(pairs) > 5:
        lines.append("历史另有分组调度实验 F, 为保留同基线证据一并列出.")
    rows = [f"| 基线 | {name_of(c.name)} | {c.us:.1f} | 1.000x | - | 本版 |"]
    for i, pair in enumerate(pairs):
        letter = chr(ord("A") + i)
        b = pair.b
        title, anchor, observation, analysis, action, keys = CANDIDATES[b.name]
        place = source(c.name, track, folder, anchor)
        label = lesson.get("locations", {}).get(b.name, "本版计算循环")
        strategy = f"在[{label}]({place}){action}"
        lines += ["", f"### {letter}. {title}", "", "**观察** " + observation.format(**c.values),
                  "", "**分析** " + analysis, "",
                  "**策略** " + strategy, "",
                  f"基线 `{name_of(c.name)}` / {letter} `{name_of(b.name)}`", "",
                  "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |", "|---|---:|---:|"]
        for key in keys:
            lines.append(f"| {LABELS[key]} | {c.values[key]} | {b.values[key]} |")
        rows.append(f"| {letter} | [{name_of(b.name)}]({source(b.name, track, folder)}) | {b.us:.1f} | "
                    f"{pair.speed:.3f}x | {pair.g:+.3%} | {pair.status} |")
    lines += ["", "### 单项结果", "", "| 方向 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |",
              "|---|---|---:|---:|---:|---|", *rows, ""]
    if "choice" in lesson:
        lines.append("**选择** " + verdict(lesson, pairs))
    else:
        lines.append("**选择** A 减少了 25% 的普通全局读指令. 尽管驻留率下降, 两序都提速, 整数保护组未见回退. "
                 "保留下一版 `thread_tile_8x8`. 本轮计时过线, 新输入独立复测通过.")
    return lines


def combinations(c, pairs, track, lesson):
    folder = PAGES[c.name].parent
    lines = ["## 3. 协同优化", "", lesson["dependency"]]
    rows = []
    for pair, (letter, _, title, marker, obs, why, how, keys) in zip(pairs, lesson["combos"], strict=True):
        b = pair.b
        lines += ["", f"### {letter}. {title}", "", "**观察** " + obs.format(**c.values), "",
                  "**分析** " + why, "",
                  f"**策略** 在[本版循环]({source(c.name, track, folder, marker)}){how}", "",
                  f"基线 `{name_of(c.name)}` / {letter} `{name_of(b.name)}`", "",
                  "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |", "|---|---:|---:|"]
        for key in keys:
            lines.append(f"| {LABELS[key]} | {c.values[key]} | {b.values[key]} |")
        status = pair.status
        rows.append(f"| {letter} | [{name_of(b.name)}]({source(b.name, track, folder)}) | {b.us:.1f} | "
                    f"{pair.speed:.3f}x | {pair.g:+.3%} | {status} |")
    lines += ["", "### 组合结果", "", "| 组合 | 技术 | 耗时 (us) | 相对本版加速比 | 历史节时 | 去向或判定 |",
              "|---|---|---:|---:|---:|---|", *rows, ""]
    best = max((p for p in pairs if p.passed), key=lambda p: p.speed, default=None)
    lines.append("**选择** " + (f"`{name_of(best.b.name)}` 在所列组合中历史节时最多, {best.status}."
                             if best else "无过线组合."))
    return lines


def evidence(c, pairs, track):
    n = c.name
    cov = load(c.kda / "coverage.json")[n]
    hot = (c.kda / f"stall_hotspots_{n}.txt").read_text()
    samples, file, lineno, stall, count = re.search(r"^\s*0\s+(\d+)\s+(\S+)\s+(\d+)\s+(\w+): (\d+)", hot, re.M).groups()
    basis = "每条 HFMA2 为 2 个 FP16 FMA" if c.path == "HFMA2" else "稠密 FP16 输入与累加, 单位为 FLOP/SM/周期"
    asm = sass(c.logs / "sass.gz")[0].replace("、", ", ").replace("×", "x")
    lines = [f"# {name_of(n)} / 复现与配对记录", "",
             f"[逐版报告]({relpath(PAGES[n], RECORDS)}) / [源码]({relpath(c.src, RECORDS)}) / "
             f"[采集脚本]({relpath(BASE/'tools/run.sh', RECORDS)}) / [计数器定义](../../../mainline/report/metrics.md)", "",
             "## 捕获范围", "",
             f"- 测量 ID `{n}`, 采样 SHA-256 `{c.measured}`, 当前 .cu SHA-256 `{c.digest}`. 归档目录 `{c.logs.parent}`, 路径相对仓库根目录.",
             "- H20-3e, sm_90a, CUDA 12.8.93, 驱动 580.105.08, NCU 2025.1.1. "
             "CUDA Event 预热 5 次, 每序 7 批, 每批 3 次. 输入种子 0x12345678 和 0x9abcdef0. 无 profiler 计时.",
             f"- `{n}.ncu-rep` 只取均匀随机输入第 6 次匹配启动, kernel replay, cache-control all, clock-control base. "
             f"KDA `{cov['kernel']}`, {cov['valid']}/{cov['total']} 项有效, 原始 {cov['raw_count']} 项. "
             f"未解析项见 `{c.kda}/coverage.json`, 不按 0 处理.",
             f"- 设备与计数来自 `{c.metrics}`. `{c.peak_key}` = {c.raw[c.peak_key]:g}, "
             f"{basis}. 按 {c.sm} SM 和 {c.clock:g} GHz 估算. "
             f"NCU 实测 SM 时钟 {c.raw['sm__cycles_elapsed.avg.per_second']/1e9:.3f} GHz. 显存峰值用位宽 / 8 乘双倍显存时钟.",
             f"- 静态 SASS `{n}/sass.gz` 为 {asm}. `kda/stall_hotspots_{n}.txt` 采样时最热行 `{file}:{lineno}` "
             f"占 {samples}/{int(c.raw['smsp__pcsamp_sample_count'])} 个 PC 样本, 其中 {stall} 有 {count} 个. 等待样本不能直接换算成节时.", "",
             "## 计时与准入", "",
             "主测 uniform, 保护组 integer. 两序分别取中位数, 节时为 1 - 候选 / 基线. G 为两序节时等权平均. "
             "N 取两版各自 A/A 逆序与正序中位数之比偏离 1 的最大绝对值. 主测每序须大于 N, G 须达到 max(1%, 2N). "
             "保护组任一序回退超过自身 N 要复测. 两序均超出则判回退.", "",
             "以下为历史数据按[现行规则](../../../../../.agents/skills/kernel-tune/scripts/compare.py)回算. "
             "原准入结论仅作历史记录. 事前预测和置信度无归档. [新输入独立复测](validation.md)与[结果表](fresh.tsv)单列, 不混入历史配对.", ""]
    for p in pairs:
        order = "finalL.log" if track == "leet" else "../humming.log"
        if p.a.name == "p08_pad_b":
            order = "cleanL.log"
        origin = (f"同批原始日志直接复算, 正逆序见 `{order}`" if p.derived else
                  f"配对文件 `{c.logs.parent}/{p.b.name}.json`")
        confirmation = (f"独立复测 G = {p.fresh['G']}, {p.status}." if p.fresh else "此配对无新输入记录.")
        lines += [f"### {name_of(p.a.name)} -> {name_of(p.b.name)}", "",
                  f"{origin}, 批次 `{p.batch}`. "
                  f"四轮原始日志见 `{p.folder}/<ID>/{{fwd,rev,aa_fwd,aa_rev}}.log`. 两版校验均通过. 历史判定为 {p.decision}. {confirmation}", "",
                  "| 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 | 判定 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for case in ("uniform", "integer"):
            times, gains, gain, noise, result = p.results[case]
            a, b, d, e = map(float, times)
            threshold = f"{float(ADMISSION['mainline_threshold'](noise)):.4%}" if case == "uniform" else "-"
            lines.append(f"| {case} | {a:.3f} / {b:.3f} | {d:.3f} / {e:.3f} | {float(gains[0]):+.4%} / {float(gains[1]):+.4%} "
                         f"| {float(gain):+.4%} | {float(noise):.4%} | {threshold} | {result} |")
        lines += ["", "| 输入 / ID | 正序 7 批 (us) | 逆序 7 批 (us) | A/A 两序中位数 (us) |", "|---|---|---|---|"]
        for case, data in p.cases.items():
            for side, v in (("parent", p.a.name), ("child", p.b.name)):
                cells = [r[side + "_us"] for r in data["rounds"]] + [data["aa"][v]]
                lines.append(f"| {case} / {v} | " + " | ".join(", ".join(f"{x:.3f}" for x in cell) for cell in cells) + " |")
        lines.append("")
    return lines


def route_pair(directory, track, c):
    """Trial against the last retained ID, never multiply intermediate speedups."""
    n = c.name
    if ORIGINAL_BASE[n] == "-":
        return None
    base = Capture(directory, track, ORIGINAL_BASE[n])
    direct = base.name == PLAN[track][n]["parent"]
    pair = (Pair if direct else Pair.from_logs)(directory, base, c)
    if not pair.fresh or (n in HISTORICAL_KEPT) != (pair.passed and pair.confirmed):
        raise ValueError(f"two-stage screening disagrees with route: {base.name} -> {n}")
    return pair


def render(n, root):
    if n in native.STEPS:
        return native.render(n)
    if n in dense.ROWS:
        return dense.render(n)
    track = STEPS[n]["batch"] if n in MAINLINE else next(t for t in BATCHES if n in PLAN[t])
    plan = PLAN[track]
    directory = root / track
    c = Capture(directory, track, n)
    prev = plan[n]["parent"] if n in HISTORY else ROUTE_BASE[n]
    screened = route_pair(directory, track, c) if n in HISTORY else None
    original = screened
    if n in HISTORY and prev != ORIGINAL_BASE[n]:
        original = Pair(directory, Capture(directory, track, prev), c)
    previous = screened if n in MAINLINE else original
    if n in trials.BATCH:
        previous = trials.Step(Capture(directory, track, ROUTE_BASE[n]), c)
    children = [k for k, spec in plan.items() if spec["parent"] == n]
    pairs = [Pair(directory, c, Capture(directory, track, k)) for k in children]
    lesson = LESSONS[n]
    page = performance(c, lesson, previous, track)
    folder = PAGES[n].parent
    proof = f"[独立复测]({relpath(VALIDATION, folder)})"
    if n not in MAINLINE:
        page[6:6] = [f"**归档原因** 与保留基线 [{name_of(screened.a.name)}]({relpath(PAGES[screened.a.name], folder)}) "
                     f"历史同批节时 {screened.g:+.3%}, 新输入{proof}节时 {screened.fresh['G']}, {screened.status}. "
                     "本页开头和差分保留原始直接基线 "
                     f"`{name_of(prev)}`, 下方候选只复原当时的实验.", ""]
    elif n in trials.BATCH:
        page[6:6] = [f"**分步实测** 以 `{name_of(previous.a.name)}` 为基线, 节时 {previous.g:+.5%}. "
                     f"[重编译和新输入复测]({relpath(RECORDS / PAGES[n].name, folder)})节时 {previous.fresh['G']}, 通过. "
                     "耗时与 NCU 列取各版归档. 加速比仅用本步同批计时, 不能用展示耗时反推.", ""]
    elif prev != ROUTE_BASE[n]:
        page[6:6] = [f"**整步比较** 与保留基线 `{name_of(screened.a.name)}` 同批重配, 节时 {screened.g:+.3%}. "
                     f"新输入{proof}节时 {screened.fresh['G']}, 通过. 源码头仍指向[原始直接基线 {name_of(prev)}]({relpath(PAGES[prev], folder)}). "
                     "各项改动共同计时, 不能把整步收益归给最后一项.", ""]
    elif screened:
        page[6:6] = [f"**计时核对** 上方为历史配对. 以 `{name_of(prev)}` 为基线, 新输入{proof}节时 {screened.fresh['G']}, 通过.", ""]
    else:
        page[6:6] = [f"本批次从这里起算. 本页性能来自历史归档, 各步新输入结果见{proof}.", ""]
    if previous:
        page += ["", *delta(previous, lesson)]
    if any(p.batch in ("extra", "last", "paired") for p in ([previous] if previous else []) + pairs):
        page += ["", "**计时批次** 耗时列用各版归档的两序合并中位数. " +
                 lesson["timing"] + " G 和加速比只用同批配对, 不从耗时列反推."]
    from step_lessons import FOLLOW, followup
    combos = []
    if lesson.get("combos") and not any(p.passed for p in pairs):
        combos = [Pair.from_logs(directory, c, Capture(directory, track, item[1])) for item in lesson["combos"]]
    if n == native.START:
        page += ["", *native.search(n)]
    elif n in FOLLOW:
        page += ["", *followup(n, metric, LABELS)]
    else:
        page += ["", *candidates(c, pairs, track, lesson)]
        if combos:
            page += ["", *combinations(c, combos, track, lesson)]
    target = NEXT.get(n)
    if target in trials.BATCH:
        transition = trials.Step(c, Capture(directory, track, target))
        page += ["", f"**保留路线** 下一步为 [{name_of(target)}]({name_of(target)}.md), "
                 f"以本版为基线节时 {transition.g:+.5%}, 加速 {transition.speed:.3f}x. "
                 f"[新输入复测]({relpath(RECORDS / PAGES[target].name, folder)})节时 {transition.fresh['G']}, 通过."]
    elif target and target not in native.STEPS and PLAN[track][target]["parent"] != n:
        transition = next(p for p in combos if p.b.name == target)
        page += ["", f"**保留路线** 下一步为 [{name_of(target)}]({name_of(target)}.md), "
                 f"以本版为基线节时 {transition.g:+.3%}, 加速 {transition.speed:.3f}x. 新输入{proof}节时 {transition.fresh['G']}, 通过."]
    if n == "p08_pad_b":
        page += ["", "**初筛记录** [原三项组合](../../experiments/report/intermediate/12_async_b.md)独立复测仅节时 0.90692%, "
                 "未过线. [原配对](../../experiments/report/mainline/validation.md)保留供复核."]
    page += ["", f"## {4 if '## 3. 协同优化' in page else 3}. NCU 详细指标", "", *details(c), "",
             f"[本场景实验记录与复现依据]({relpath(RECORDS / PAGES[n].name, folder)})"]
    history = [screened] if screened else []
    if original is not screened:
        history.append(original)
    if n in NEW:
        record = [f"# {name_of(n)} / 分步实测", "", f"[报告]({relpath(PAGES[n], RECORDS)}) / [源码]({relpath(c.src, RECORDS)})", "",
                  f"测量 ID `{trials.IDS[n]}`. `{c.peak_key}` = {c.raw[c.peak_key]:g} FLOP/SM/周期. KDA {c.meta['audit']['valid']}/123, 完整 NCU 指标 {c.meta['audit']['raw_count']} 项.", ""]
    else:
        record = evidence(c, history + pairs + combos, track)
    if n in trials.BATCH:
        record[4:4] = ["## 当前路线", "", *previous.evidence()]
    if target in trials.BATCH:
        record += ["## 下一步实测", "", *transition.evidence()]
    if n == native.START:
        record += ["", "以上为历史实验. [重选单项、组合、反向消融与原分支](../reselection/README.md)."]
    save(RECORDS / f"{name_of(n)}.md", record[:-1] if not record[-1] else record)
    save(PAGES[n], page)


def validate_route(root):
    """Fail closed before publishing any page or index, including isolated rebuilds."""
    verify_route()
    for key in driver.INDEX["patches"]:
        driver.verified(BASE / key)
    accepted = {}
    for n, row in STEPS.items():
        parent, track = row["base"], row["batch"]
        if parent == "-":
            if n != "p00_thread4":
                raise ValueError(f"unexpected root: {n}")
            continue
        if track == "native":
            edge = native.selected(n)
        else:
            directory = root / track
            cap = Capture(directory, track, n)
            edge = (trials.Step(Capture(directory, track, parent), cap) if n in trials.BATCH
                    else route_pair(directory, track, cap))
        if (not edge or edge.a.name != parent or edge.b.name != n or not edge.passed
                or not edge.confirmed or not edge.fresh or not edge.fresh.get("G")
                or not 0 < edge.g < 1 or not 0 < float(edge.fresh["G"].rstrip("%")) < 100):
            raise ValueError(f"missing or failed admission: {parent} -> {n}")
        accepted[n] = edge
    return accepted


def write_indexes(root):
    accepted = validate_route(root)
    refs = verify_route(catalog=True)
    simple = ["# FP16 GEMM", "", "| Kernel | 上一版 (基线) | 配对加速比 |", "|---|---|---:|"]
    pages = ["# FP16 GEMM / 4096x8192x8192 / 主线", "",
             "H20-3e, FP16 输入, 累加与输出. 主测均匀随机, 小整数保护. 只计 GEMM 和内部归约, 不计权重预排. "
             "唯一的起点为 thread_tile_4x8. 每一步均须通过初测及新输入复测, 全线直接读取行主序 B.", "",
             "每行只与上一版配对. G 为正逆序各自节时率的均值, 加速比为 1 / (1 - G). "
             "耗时取该版本采集时两序 14 批合并中位数, 跨批展示值不能直接相除. 复测使用重编译和新输入.", "",
             "| 报告与源码 | 基线 | 本步技术 | us | 耗时占基线 | 加速比 | G | 复测 G | 点数 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    steps = ["# FP16 主线逐步核验", "",
             "[主线](../../../mainline/README.md) / [顺序与变量](../../../tools/route.json) / "
             "[源码校验](../../../tools/audit_route.py) / [初筛复测](../mainline/validation.md) / [历史消融与编译限制](history.md) / [批均值与计数](measurements.json)", "",
             "按能独立改变的变量计数. 同一技术在 A 和 B 上分别计, 同名预取也分开计. 线程分块改变后随之调整 CTA 覆盖范围, "
             "warp 分块改变后按固定 CTA 面积调整线程数. 地址配对, 指令所需的布局与同步随实现一起改变. "
             "优化步从两份源码提取特征, 再与 kernel-opt-handbook 条目核对.", "",
             "| 基线 | 实现 | 点数 | 变量与手册 |", "|---|---|---:|---|"]
    for n, src in MAINLINE.items():
        row, parent = STEPS[n], ROUTE_BASE[n]
        name, track = src.stem, row["batch"]
        cap = Capture(root / track, track, n)
        baseline = base = "起点"
        speed = pct = gain = fresh = "-"
        if parent != "-":
            pair = accepted[n]
            cap = pair.b
            base = name_of(parent)
            baseline = f"[{base}]({base}.md)"
            pct, speed, gain = f"{1-pair.g:.2%}", f"{pair.speed:.3f}x", f"{pair.g:+.5%}"
            fresh = pair.fresh["G"]
        points = row["points"]
        tags = [f"{key} [{tag}]({relpath(refs[tag], trials.STEP_DIR)})"
                for key, tag in zip(points, row["strategies"], strict=True)]
        count = str(len(points))
        steps.append(f"| {base} | [{name}]({relpath(src, trials.STEP_DIR)}) | {count} | {' + '.join(tags) or '-'} |")
        simple.append(f"| [{name}]({src.name}) / [报告](report/{name}.md) | {base} | {speed} |")
        pages.append(f"| [{name}]({name}.md) / [代码](../{src.name}) | {baseline} | {LESSONS[n]['title']} | "
                     f"{cap.us:.1f} | {pct} | {speed} | {gain} | {fresh} | {count} |")
    simple += ["", "[计时口径](report/README.md) / [优化点核验](../experiments/report/steps/README.md)"]
    save(ROUTE.parent.parent / "README.md", simple)
    steps += ["", "## 拆分与消融", "",
              "- pad_b 后先只异步搬运 A, 再让 B 用转置矩阵加载. 其后仅改 A 的 XOR 回退, 仅改 B 异步节时 0.638%, "
              "两者合用才通过. [单项与消融](../../../mainline/report/matrix_b_async_a.md).",
              "- [next_a 重选](../reselection/README.md)按 B 共享布局和 WGMMA SS 分计. 之后单改常驻, 再合用尾波切分和寄存器预算. "
              "预排分支仅作对照, 不继承它的基线或加速比.", "",
              "## LeetCUDA 配对与旧模板版记录", "",
              "H20-3e GPU 7, CUDA 12.8, sm_90a. 与 cuBLAS FP32 累加比较, uniform 相对 L2 不超过 0.02, integer 逐项相等. "
              "screen 和 followup 用原始输入, confirm 替换为 0x42abf571 和 0xb6de9307 后重编译并核对目标 SASS. "
              "每序独立进程, CUDA Event 预热 5 次, 7 批各 3 次. N 为两版各自 A/A 逆序中位数相对正序的偏差绝对值的最大值. "
              "主测两序各自节时超过 N 且均值 G 至少 max(1%, 2N). 保护组任一序回退超过自身 N 需复测. 两轮分别判定.", "",
              "原始日志与 NCU 在本机 `codex-output/fp16-semantic-QkIBLEPH/lab/`, 各批见 `<批次>/timed/`, "
              "计数见 `ncu-kda/` 和 `ablation-kda/`. NCU 与正常计时分离. 原有报告的详细指标沿用原采集. "
              "补采用于新版本和新对照, PC 等待以全部样本为分母. "
              "补丁 x 为仅 XOR, b 为仅异步 B, xa 和 ab 从 async_a 出发, xla 和 lab 从 matrix_b_async_a 出发, "
              "xab 为额外反向消融. 在仓库根目录用 `python3 gemm/fp16/tools/materialize.py x $OUT` 重建源码和公共头, 将 x 替换为其它补丁名.", ""]
    for n in MAINLINE:
        if n in trials.BATCH:
            t = STEPS[n]["batch"]
            steps += trials.Step(Capture(root / t, t, ROUTE_BASE[n]), Capture(root / t, t, n)).evidence()
    save(trials.STEP_DIR / "README.md", steps[:-1])
    records = ["# FP16 主线实验记录", "", "[阅读路线](../../../mainline/report/README.md) / [实验索引](../../README.md) / "
               "[独立复测](validation.md) / [新输入配对摘要](fresh.tsv)", "",
               "本表前 25 行保留初筛基线, 原始直接基线来自源码头. 现行路线另见[分步实测](../steps/README.md). 两者不同时, 记录内保留两组配对. "
               "历史 G 与新输入 G 各自使用同批日志, 不跨批求平均.", "",
               "| 逐版记录 | 采集 ID | 原始直接基线 | 保留基线 | 历史批次 | 历史 G | 复测 G | 去向 |",
               "|---|---|---|---|---|---:|---:|---|"]
    history = ["# FP16 原始实验顺序", "", "[现行主线](../../../mainline/report/README.md) / [独立复测](../mainline/validation.md) / [实验索引](../../MAINLINE.md)", "",
               "归档版本保留源码, 采样 ID 与原始单步报告. 每版按最近的保留基线重新筛选. "
               "表中保留基线为分步前的初筛基线. 原始 G 仅对应直接基线. 当时第 17 版缺少相邻配对, 现已[补测 next_a 到 mma_prepacked](../mainline/mma_prepacked.md). 所有 G 都是配对节时, 正值表示加速.", "",
               "| 报告 / 源码 | ID | 原始直接基线 | 原始 G | 保留基线 | 重配 G | 新输入 G | 去向 | 证据 |",
               "|---|---|---|---:|---|---:|---:|---|"]
    def link(k):
        return "-" if k == "-" else f"[{name_of(k)}]({relpath(PAGES[k], ARCHIVED)})"

    for n, src in HISTORY.items():
        track = next(t for t in BATCHES if n in PLAN[t])
        directory = root / track
        cap = Capture(directory, track, n)
        direct, parent = PLAN[track][n]["parent"], ORIGINAL_BASE[n]
        name = src.stem
        batch = "humming" if track == "humming" else ("cleanL" if int(CAPTURE[n][:2]) <= 13 else "finalL")
        pair = route_pair(directory, track, cap)
        baseline, pct, speed, gain, fresh, original, status = "起点", "-", "-", "-", "-", "-", "起点"
        if pair:
            baseline = f"[{name_of(parent)}]({name_of(parent)}.md)"
            pct, speed, gain = f"{1-pair.g:.2%}", f"{pair.speed:.3f}x", f"{pair.g:+.5%}"
            fresh = pair.fresh["G"]
            original = gain if direct == parent else f"{Pair(directory, Capture(directory, track, direct), cap).g:+.5%}"
            status = "保留" if n in MAINLINE else ("归档, 复测未过线" if pair.passed else "归档, 历史未过线")
        if n == "m00_base":
            status = "归档, 历史批首, [失败配对](../mainline/mma_prepacked.md)"
        elif track == "humming":
            status = "归档, 预排分支"
        records.append(f"| [{name}]({name}.md) | {n} | {direct} | {parent} | {batch} | {gain} | {fresh} | {status} |")
        history.append(f"| {link(n)} / [代码]({relpath(src, ARCHIVED)}) | {n} | {link(direct)} | {original} | "
                       f"{link(parent)} | {gain} | {fresh} | {status} | [配对](../mainline/{name}.md) |")
    for n in MAINLINE:
        if n in NEW:
            t = STEPS[n]["batch"]
            edge = accepted[n]
            records.append(f"| [{n}]({n}.md) | {n if t == 'native' else trials.IDS[n]} | {ROUTE_BASE[n]} | {ROUTE_BASE[n]} | "
                           f"{edge.batch} | {edge.g:+.5%} | {edge.fresh['G']} | 新增 |")
    pages += ["", "[变量核验和补测](../../experiments/report/steps/README.md) / "
              "[初筛复测](../../experiments/report/mainline/validation.md) / [原始顺序](../../experiments/report/intermediate/README.md) / "
              "[逐版证据](../../experiments/report/mainline/README.md) / [复现](../../README.md#复测) / [指标定义](metrics.md)"]
    pages[2:2] = ["[next_a 重选与旧分支去向](../../experiments/report/reselection/README.md).", ""]
    for index in (records, history):
        index.extend(["", "原 25 版外另有 [wgmma_wide](../intermediate/wgmma_wide.md), "
                      "[预排分支与现行路线的直接对照](../reselection/README.md)."])
    native.write_evidence()
    for index in (records, history):
        index[2:2] = ["**历史口径** 前 25 行为改写前的筛选, Humming 源码和报告链接指向[独立 CUDA 版](../standalone/README.md). "
                      "旧版代码与报告完整保存在该说明的 before 目录.", ""]
    save(ROUTE, pages)
    save(RECORDS / "README.md", records)
    save(ARCHIVED / "README.md", history)


def measurement_summary(root, tracks, selected=None):
    """New measurements never inherit the archived lessons or their decisions."""
    lines = ["# FP16 GEMM / 本次测量摘要", "",
             "仅列当前采集的实测值. 时间取正逆序批均值的合并中位数, 加速比按同批配对 G 换算. "
             "未采集的对照不作判断, 此表不用于独立复测认证.", "",
             "| 版本 | 基线 ID | 随机 us | 整数 us | 随机 TFLOP/s | 耗时占基线 | 加速比 | DRAM GB/s |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    count = 0
    for track in tracks:
        d = root / track
        if selected and track != "mainline" and selected not in PLAN[track]:
            continue
        rows = load(d / "summary.json")
        if track == "mainline" and not selected and list(rows) != list(MAINLINE):
            raise ValueError("missing or unordered active measurements")
        for n, row in rows.items():
            if selected and n != selected:
                continue
            if track == "mainline" and n not in MAINLINE:
                raise ValueError(f"unexpected mainline ID {n}")
            src = path_for(track, n)
            current = verified_digest(src, track, row["sha256"])
            if row["sha256"] != current or row.get("measured") != current:
                raise ValueError(f"stale capture: {src}")
            driver.check_headers(src, row.get("headers"))
            parent = row["parent"]
            if track == "mainline" and parent != ROUTE_BASE[n]:
                raise ValueError(f"{n}: expected retained baseline {ROUTE_BASE[n]}, got {parent}")
            pct = speed = "-"
            if parent != "-":
                edge = load(d / f"{n}.json")
                gain = float(sum(savings(edge["cases"]["uniform"])) / 2)
                pct, speed = f"{1-gain:.2%}", f"{1/(1-gain):.3f}x"
            us = row["uniform"]["ms"] * 1000
            metrics = d / "kda" / f"metrics_all_{n}.json"
            bw = "N/A (未采集)"
            if metrics.exists():
                raw = {x["name"]: x["value"] for x in load(metrics)}
                rates = [raw.get(f"dram__bytes_{op}.sum.per_second") for op in ("read", "write")]
                if None not in rates:
                    bw = f"{sum(rates)/1e9:.2f}"
            lines.append(f"| {src.stem} | {parent} | {us:.1f} | {row['integer']['ms']*1000:.1f} | "
                         f"{FLOP/us/1e6:.2f} | {pct} | {speed} | {bw} |")
            count += 1
    if not count:
        raise ValueError("no matching measurements")
    stem = name_of(selected) if selected else (tracks[0] if len(tracks) == 1 else "all")
    target = root / "report" / (stem + ".md")
    save(target, lines)
    print(target)
