"""Render the paired result tables in the standalone report. See native/README.md."""

import csv
from pathlib import Path
import sys
import re


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def index(path, batch="S4-clean"):
    return {
        (int(d["pages"]), int(d["mode"]), d["name"]): d
        for d in read(f"native/{batch}/{path}.csv")
    }


def render():
    t = index("times")
    p = index("pmc")
    g = read("native/S4-clean/comparisons.csv")
    names = ["v2", "N3P128", "v3", "v4", "v12", "N3P256", "N3P64", "N2P128", "N2P32"]
    main = ["v2", "N3P128", "v3", "v12"]
    lines = []

    def add(*s):
        lines.extend(s)

    def table(cols):
        add("| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1))

    def row(cols):
        add("| " + " | ".join(cols) + " |")

    def pair(x, L, name, key, d=0, div=1):
        vals = [
            f"{float(x[L, z, name][key]) / div:,.{d}f}"
            if x[L, z, name].get(key)
            else "缺测"
            for z in (0, 1)
        ]
        return vals[0] if vals[0] == vals[1] else " / ".join(vals)

    def sub(title):
        add("", "<details>", f"<summary>{title}</summary>", "")

    def end():
        add("", "</details>", "")

    add(
        "### S4 · 同批独立计时",
        "",
        "BW1102，72 CU。主测核心频率 30 次快照中 28 次为 1300 MHz，另两次为 600 MHz，未按频率修正计时。P 为每组 CTA 上限。N3、N2 分别表示原生模板的三行与双行实例。下表为中位数，双值按全随机 / 零前缀排列。",
        "",
    )
    table(["实现", "1769 页 μs", "有效 TFLOP/s", "256 页 μs", "有效 TFLOP/s"])
    for name in names:
        row(
            [name] + [pair(t, L, name, k, 3) for L in (1769, 256) for k in ("us", "tf")]
        )
    sub("双序收益与噪声 · 每行只比较同机、同输入、同长度")
    table(
        [
            "页数 / 输入",
            "起点 → 目标",
            "正序节时",
            "逆序节时",
            "两序平均",
            "最大 A/A′",
            "加速比",
        ]
    )
    for x in g:
        if (
            x["base"] == "N2P32"
            or x["base"] == "N3P256"
            or x["base"] == "N2P128"
            and x["target"] == "v3"
        ):
            continue
        row(
            [
                x["pages"] + (" / 随机" if x["mode"] == "0" else " / 前缀"),
                x["base"] + " → " + x["target"],
            ]
            + [f"{float(x[k]):+.3f}%" for k in ("forward", "reverse", "mean_pct")]
            + [f"{float(x['aa_pct']):.4f}%", f"{float(x['speedup']):.3f}×"]
        )
    end()
    sub("每个配置的 P10–P90 · 单位 μs")
    table(["实现", "长随机", "长前缀", "短随机", "短前缀"])
    for name in names:
        row(
            [name]
            + [
                f"{float(t[L, z, name]['p10']):.3f}–{float(t[L, z, name]['p90']):.3f}"
                for L in (1769, 256)
                for z in (0, 1)
            ]
        )
    end()
    add(
        "### 每行页的工作与等待",
        "",
        "1769 页。计数除以 R，不乘周期系数。LDS 发射等待取 hipprof 常规遍，其余等待来自 rocprof。各组独立采样，事件可能重叠。",
        "",
    )
    table(["每行页", *main])
    for label, k in [
        ("向量读", "SQ_INSTS_VMEM_RD"),
        ("向量写", "SQ_INSTS_VMEM_WR"),
        ("VALU", "SQ_INSTS_VALU"),
        ("SALU", "SQ_INSTS_SALU"),
        ("分支", "SQ_INSTS_BRANCH"),
        ("LDS 指令", "SQ_INSTS_LDS"),
        ("LDS 冲突", "SQ_LDS_BANK_CONFLICT"),
        ("LDS 发射等待", "SQ_WAIT_INST_LDS"),
        ("标量发射等待", "SQ_WAIT_INST_SCA"),
        ("向量算术发射等待", "SQ_WAIT_INST_VALU"),
        ("VM 依赖等待", "SQ_WAIT_CNT_VM"),
        ("LGKM 依赖等待", "SQ_WAIT_CNT_LGKM"),
        ("屏障等待", "SQ_WAIT_BARRIER"),
        ("TCC 未命中", "TCC_MISS"),
        ("TCP→TA 停顿实例和", "TCP_TCP_TA_DATA_STALL_CYCLES"),
    ]:
        row([label] + [pair(p, 1769, n, k, 2, 53070) for n in main])
    sub("原生模板的行数和调度 · 各配置每次 launch 绝对计数")
    table(
        [
            "页数 / 版本",
            "CTA",
            "wave",
            "VMEM 读",
            "LDS 指令",
            "冲突",
            "LDS 发射等待",
            "屏障等待",
        ]
    )
    for L in (1769, 256):
        for name in names:
            if not name.startswith("N"):
                continue
            row(
                [f"{L} / {name}"]
                + [
                    pair(p, L, name, k)
                    for k in [
                        "grid",
                        "SQ_WAVES",
                        "SQ_INSTS_VMEM_RD",
                        "SQ_INSTS_LDS",
                        "SQ_LDS_BANK_CONFLICT",
                        "SQ_WAIT_INST_LDS",
                        "SQ_WAIT_BARRIER",
                    ]
                ]
            )
    end()
    add(
        "### 实采事件与可比指标",
        "",
        "每一遍对应一个目标 launch。按基础名称去重，hipprof 26 项，rocprof 39 项，重复 7 项。TA 和 TCP 的实例求和，TCC 两条通路单列。数组实例、复测和派生量均不计为新增事件。相同显示值合并为单值。",
        "",
    )
    events = read("evidence/catalog.csv")
    assert len(events) == 58
    groups = ["math", "waits", "pipes", "front", "lanes"]
    missing = [
        k
        for k in groups
        if not Path(f"native/S4-clean/verified/{k}-256-1/out.csv").exists()
    ]
    n = len(read("native/S4-clean/passes.csv"))
    assert n == 288 - 9 * len(missing)
    if missing:
        found = sum(bool(p[256, 1, "N3P128"].get(e["name"])) for e in events)
        add(
            f"S4 已核对 {n}/288 条记录。长序列两输入与短随机各 58 项。短零前缀采至 {found} 项后，空闲检查发现显存占用，停采 {'、'.join(missing)}。缺测项保留空缺。",
            "",
        )
    else:
        add(
            "S4 的 288/288 条记录均已核对。短零前缀的 math 完成后因显存占用中断，其余四组在同一设备恢复空闲后使用原二进制补采。",
            "",
        )
    for L, cols in [(1769, main), (256, ["N3P128", "N2P32", "v3", "v12"])]:
        sub(f"{L} 页 · 58 项基础事件，每次 launch 的原始计数")
        table(["事件", *cols])
        for e in events:
            k = e["name"]
            row([k] + [pair(p, L, n, k) for n in cols])
        end()
        sub(f"{L} 页 · 缓存、访存、就绪与有效 lane")
        table(["指标", *cols])
        for label, k, d, scale in [
            ("TCC 命中 %", "hit_pct", 2, 1),
            ("外部读模型 MB", "read_bytes_model", 3, 1e6),
            ("外部写模型 MB", "write_bytes_model", 3, 1e6),
            ("TCP 命中模型 %", "tcp_hit_pct", 2, 1),
            ("每读请求延迟计数", "tcp_to_tcc_read", 2, 1),
            ("每 wave 延迟计数", "tcp_wave_latency", 2, 1),
            ("SQC 指令命中 %", "ICACHE_hit_pct", 3, 1),
            ("SQC 数据命中 %", "DCACHE_hit_pct", 3, 1),
            ("就绪 wave-cycle %", "ready_pct", 2, 1),
            ("VALU 活跃 lane %", "valu_lane_pct", 2, 1),
        ]:
            row([label] + [pair(p, L, n, k, d, scale) for n in cols])
        end()
    paired = index("times", "S6-paired")
    add(
        "### S6 · 完整双序复测",
        "",
        "BW1101，64 CU。独立重跑全部 8 个计时进程，先短后长，先逆后正。37 次核心频率快照为 1350 MHz，2 次为 600 MHz。表中为合并中位数，单位 μs。两长度、两输入中 v2 → N3P128、N3P128 → v3 和 N3P128 → v12 均通过双序门槛。",
        "",
    )
    table(["实现", "长随机", "长前缀", "短随机", "短前缀"])
    for name in names:
        row(
            [name]
            + [
                f"{float(paired[L, z, name]['us']):.3f}"
                for L in (1769, 256)
                for z in (0, 1)
            ]
        )
    sub("S6 双序复测 · 核心对照")
    table(
        [
            "页数 / 输入",
            "起点 → 目标",
            "正序节时",
            "逆序节时",
            "两序平均",
            "最大 A/A′",
            "加速比",
        ]
    )
    for x in read("native/S6-paired/comparisons.csv"):
        if x["base"] == "v2" or (
            x["base"] == "N3P128" and x["target"] in ("v3", "v12", "N2P32")
        ):
            if x["target"] != "N2P32":
                assert x["pass_gate"] == "True"
            row(
                [
                    x["pages"] + (" / 随机" if x["mode"] == "0" else " / 前缀"),
                    x["base"] + " → " + x["target"],
                ]
                + [f"{float(x[k]):+.3f}%" for k in ("forward", "reverse", "mean_pct")]
                + [f"{float(x['aa_pct']):.4f}%", f"{float(x['speedup']):.3f}×"]
            )
    end()
    return "\n".join(lines).strip()


path = Path("reports/native.md")
s = path.read_text()
block = "<!-- native-s4 -->\n" + render() + "\n<!-- /native-s4 -->"
if "<!-- native-s4 -->" in s:
    out = re.sub("<!-- native-s4 -->.*?<!-- /native-s4 -->", block, s, flags=re.S)
else:
    assert "### S6 · 首轮" in s
    out = s.replace("### S6 · 首轮", block + "\n\n### S6 · 首轮")
if "--check" in sys.argv:
    assert s == out
else:
    path.write_text(out)
