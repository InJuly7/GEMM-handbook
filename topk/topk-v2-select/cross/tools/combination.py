"""Compare the short variants on one fixed repair kernel. Audit diagnostic votes separately."""

from collections import Counter
from hashlib import sha256
from statistics import median
from pathlib import Path
import re
from followup import table, counters
from route import data, edges
from overview import verdict


def votes_at_stride(n, head, middle):
    # Independent count from the score layout used by votes.py.
    center = n // 2
    ones = set(range(head, 64)) | set(range(center - 32, center + 32))
    ones.difference_update(range(center, center + min(32, middle)))
    if middle > 32:
        ones.difference_update(range(center - 32, center - 32 + middle - 32))
    ones.update(range(128, 128 + 2048 - len(ones)))
    assert len(ones) == 2048 and center not in ones
    assert sum(i not in ones for i in range(64)) == head
    assert sum(i not in ones for i in range(center - 32, center + 32)) == middle
    return sum(n * i // 64 not in ones for i in range(64))


def vote_check(sweep=False, fusion=False):
    sweep = sweep or fusion
    driver = "fusion_votes" if fusion else "sweep" if sweep else "votes"
    root = Path("evidence") / driver
    assert (root / "exit.log").read_text() == "OK\n"
    assert re.search(
        r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
        (root / "status.log").read_text(),
        re.M,
    )
    names = ["ay3", "d04", "d06"] if sweep else ["ay3", "d01", "d03", "d04"]
    if fusion:
        names = ["ay3", "bh0", "bj2", "bn1", "e01"]
    if sweep:
        text = Path("tools/votes.py").read_text()
        assert (root / "driver.py").read_text() == text.replace(
            '"ay3", "d01", "d03", "d04"', ", ".join(f'"{name}"' for name in names)
        )
    prev, child = names[-2:]
    hashes = (root / "files.sha").read_text().splitlines()
    expected = {}
    for file in [driver + ".sh", "votes.py", "check_outputs.py", "idle.sh"]:
        p = Path("tools") / file
        expected[str(p)] = sha256(
            (p if p.exists() else Path("..") / p).read_bytes()
        ).hexdigest()
    for n in names:
        expected[n + ".so"] = (
            (
                Path("evidence")
                / ("fusion" if fusion else "spread" if sweep else "combo")
                / (n + ".sha")
            )
            .read_text()
            .splitlines()[1]
            .split()[0]
        )
    assert hashes == [h + "  " + key for key, h in expected.items()]
    logs = iter((root / "measure.log").read_text().splitlines())
    assert "pci_bus_id=192," in next(logs)
    rows = [
        ("| 长度 | 首 / 中 / 均匀票数 | " if sweep else "| 长度 | 首 / 中票数 | ")
        + " | ".join(n + " μs" for n in names)
        + f" | {prev} → {child} 正 / 逆 | A/A |",
        "|---:|" + "---:|" * (len(names) + 3),
    ]
    for length in (8188, 16380):
        for h, c in [(64, 64), (64, 16), (64, 15), (15, 64), (15, 15)]:
            prefix = f"{length} {h} {c}"
            assert next(logs) == f"checked {prefix} 1753088"
            samples = {(n, o, a): [] for n in names for o in (0, 1) for a in (0, 1)}
            for order in (0, 1):
                for rnd in range(13):
                    for rep in range(2):
                        for n in names[:: 1 - 2 * order]:
                            a = (rnd + rep) % 2
                            row, val = next(logs).rsplit(" ", 1)
                            assert (
                                row == f"time {prefix} {order} {n} {rnd} {a}"
                                and 0 < float(val) < 1e6
                            )
                            samples[n, order, a].append(float(val))
            med = {k: median(v) for k, v in samples.items()}
            us = " | ".join(
                f"{median(samples[n, 0, 0] + samples[n, 1, 0]):.2f}" for n in names
            )
            gain = " / ".join(
                f"{1 - med[child, o, 0] / med[prev, o, 0]:+.2%}" for o in (0, 1)
            )
            noise = max(
                abs(med[n, o, 1] / med[n, o, 0] - 1) for n in names[-2:] for o in (0, 1)
            )
            extra = f" / {votes_at_stride(length, h, c)}" if sweep else ""
            rows.append(
                f"| {length} | {h} / {c}{extra} | {us} | {gain} | {noise:.2%} |"
            )
    assert next(logs, None) is None
    print(
        "vote diagnostics",
        len(rows) - 2,
        "cases,",
        10 * len(names) * 2 * 13 * 2,
        "samples",
    )
    return "\n".join(rows)


def waves():
    lines = [
        "| 输入 | 逐项线程更新 | 合并后线程更新 | 逐项 wave 指令 | 合并后 wave 指令 | 预计减少 | 实测减少 · 组合 / 换序 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data("waves"):
        vals = [
            f"{int(row[k]):,}"
            for k in [
                "scalar",
                "packed",
                "scalar_waves",
                "packed_waves",
                "expected_delta",
                "combo_ay3_d01",
                "retest_ay3_d01",
            ]
        ]
        lines.append(
            "| "
            + row["mode"]
            + " | "
            + " | ".join(vals[:5])
            + " | "
            + " / ".join(vals[5:])
            + " |"
        )
    return "\n".join(lines)


def paired_table():
    clocks = {(r["mode"], r["version"]): r for r in data("paired_critical")}
    lines = [
        "| 输入 | 进入行数 / 总行数 | 向量命中率 | 整波命中 / 总波次 | 整波命中率 | 选择 μs | 修复 μs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data("paired_model"):
        m = r["mode"]

        def pair(key):
            return " → ".join(f"{float(clocks[m, n][key]):.2f}" for n in ["ay3", "bd2"])

        lines.append(
            f"| [{m}](../evidence/paired_model.csv) | {r['active_rows']} / {r['rows']} | {int(r['fast_vectors']) / int(r['full_vectors']):.2%} | {r['all_fast_waves']} / {r['waves']} | {int(r['all_fast_waves']) / int(r['waves']):.2%} | {pair('select_us')} | {pair('repair_us')} |"
        )
    return "\n".join(lines)


def main():
    cases = "CIXDJFUZHLRATOSMPNYKQVW"
    for n in ("d01", "d04"):
        print(n, Counter(verdict(edges["retest", m, "ay3", n]) for m in cases))
    lines = [
        "# 在 ay3 上复测短行选择",
        "[入口](../README.md) · [组合批](combo.md) · [23 组复测](retest.md) · [复算表](../evidence/compare.csv)",
        "组合批和换序批都用 ak2 原主程序。保持 ay3 的长行选择、修复和调用约定。每组分别比较正逆序的完整 TopK 中位数，平均节时超过 0.5% 且两序各自超过最大 A/A 才判提速。μs 栏为合并中位数。短行数据 A、O 是分散分数，R、T 有 2048 个等距胜者。",
        "## 只改四位合并",
        "[d01](../patches/ay3-d01.diff) 对单个 float4 的四个直接入选标志先做位或，每向量最多一次原子更新。位宽仍由原分发确定，平分候选仍走原流程。d05 只固定位宽，d02 同时固定位宽和合并，因而能在两个位宽版本交叉验证。",
        table(
            "combo",
            "AORT",
            [("ay3", "d01"), ("ay3", "d05"), ("d05", "d02"), ("d01", "d02")],
        ),
        "## 复用中心桶与广播",
        "d03 将采样得到的中心桶传给寄存器分支。d04 将前 64 项改成中心附近的 64 项，广播第 32 号 lane 的桶。d03 → d04 包含采样位置和广播两处变化。四项中只有 T 的这一步单独过线。",
        table("combo", "AORT", [("d02", "d03"), ("d03", "d04")]),
        "## 组合与长行",
        "[ay3 → d04](../patches/ay3-d04.diff) 的总效果含四位合并。不能把全部变化归给采样。",
        table("combo", "AORTCHDJIXF", [("ay3", "d04")]),
        "## 23 组换序复测",
        "本批按 d04、ay3、d01、ak2 加载，再反向复测。未合并两批样本。",
        table("retest", cases, [("ay3", "d01"), ("ay3", "d04")]),
        "## 前缀与短行专项复测",
        "P 的前 2048 项获胜。Q 的 2045 个前缀胜者后另有 3 项获胜，W 的前 2046 项之外还有中心 2 项。这三组只使用长行。此次更换版本位置后复测，短行另按 T、A、O、R 顺序检查。",
        table("prefix", "WPQAORT", [("ay3", n) for n in ("d01", "d02", "d03", "d04")]),
        "### 长行指令核对",
        "在 [HCU 汇编](../evidence/combo/ay3.s.gz) 中，长度大于 16384 的分支进入 Streaming，在汇合处将 s[0:1] 清零，随后越过 Register2/4。[抽取脚本](../tools/long_path.py) 去除该寄存器分支并统一局部标签的编号，保留普通指令的顺序、寄存器和分支目标。七个版本剩余的 [7056 条静态指令和 487 个标签](../evidence/long_path.csv) 完全一致。这项检查不代表二进制地址、分支距离或执行时长一致。d03、d04 和 d06 的整个选择内核比 ay3 多用 1 个 VGPR。",
        "## 选择阶段计数",
        "在组合批的四组短行中，d01 比 ay3 执行更少的 LDS 指令。VMEM 读指令相同。A、O 的 LDS 冲突上升，R、T 的冲突下降。d04 比 d03 每组增加 13,696 条 LDS 指令，恰好等于 856 行 × 每行 16 个 wave。静态资源见[反汇编摘要](../evidence/isa.csv)。",
        counters("combo", "AORT", "ay3 d01 d02 d03 d04 d05", "ragged"),
        "### 为什么每个向量最多一项入选也会省指令",
        "O 和 T 每个 float4 至多包含一个直接胜者，此时一个线程的更新次数没有变化。不同线程的胜者可以在不同分量。若同一 wave 的线程分别在第 0 和第 3 项入选，逐项写要执行两条带不同活动掩码的 OR，合并后只需一条。",
        "按 [ak2 输入公式](../src/ak2.cu#L1572) 重建阈值桶和直接入选位置，含左侧填充。四组对齐长度均为 4 的倍数，没有标量尾部。逐项统计每个 wave 有多少个分量命中至少一个线程，合并后统计有多少个 wave 非空。[模拟](../tools/wave_count.py) 只计直接入选的位图 OR。实测是整个选择阶段 SQ_INSTS_LDS 之差，另含直方图和平分处理。[六组消融](../evidence/waves.csv) 在 R、T 的差值均与预测一致，A、O 有小幅偏差。",
        waves(),
        "## 设备时间戳",
        "[组合批](../evidence/combo_critical.csv)和[前缀批](../evidence/prefix_critical.csv)的 KDA 结果每格为选择 / 修复中位数，单位 μs。计时与无 profiler 的 HIP event 分列。",
    ]
    for batch, modes, names in [
        ("combo", "AORTCHDJIXF", ["ay3", "d01", "d02", "d03", "d04", "d05"]),
        ("prefix", "WPQ", ["ay3", "d01", "d02", "d03", "d04", "ak2"]),
    ]:
        crit = {(r["mode"], r["version"]): r for r in data(batch + "_critical")}
        clock = ["| 输入 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for m in modes:
            clock.append(
                f"| [{m}](../evidence/{batch}_trace/{m}.csv.gz) | "
                + " | ".join(
                    f"{float(crit[m, n]['select_us']):.2f} / {float(crit[m, n]['repair_us']):.2f}"
                    for n in names
                )
                + " |"
            )
        lines.append("\n".join(clock))
    lines.extend(
        [
            "## 采样阈值压力测试",
            "另用 [Python 驱动](../tools/votes.py) 加载同一批库。每组 856 行，恰好 2048 个值为 1，其余为 0，行首无偏移。中心元素为 0。首 / 中分别表示开头和中心两个 64 项窗口中 0 的个数。每行移动一个胜者即能让中心票数从 16 降到 15。所有样本无溢出。对每个库检查 NumPy 稳定排序、输入和队列保护区，再用默认流的设备事件测整次调用。正逆序各 13 轮，每轮两次，每次取三次调用均值。此处为专门构造的[诊断数据](../evidence/votes/measure.log)，与原驱动 23 组分列。",
            vote_check(),
            "### 各取 64 点，改变覆盖范围",
            "[d06](../patches/d04-d06.diff) 在第 i 个 lane 取相对位置 floor(i × n / 64)。第 32 个位置仍是中心，采样次数、聚合门槛、写回和修复都保留。n 在 2049 至 16384 之间，乘积不超过 1032192，所有点仍在有效行内。均匀采样的票数由得分位置推算。下面保持相同输入，用 [同一脚本](../evidence/sweep/driver.py) 更换加载库，[计时独立保存](../evidence/sweep/measure.log)。",
            vote_check(sweep=True),
            "两处局部采样都只有 15 票时，d06 在 8188 行长节时约 41%，在 16380 行长节时约 56%。反过来，原中心窗口达到 16 票的六组，d06 相对 d04 变慢约 1.6% 至 2.7%。不同驱动进程间不做直接相减。",
            "### 原驱动交叉验证",
            "与压力测试分开看。均匀采样可能访问更多缓存行。固定的 64 点仍可被周期性数据误导，例如只在这些位置中挑 49 个非中心位置置 1，并将其余胜者放在未采样的位置。即使 0 占绝大多数，中心桶此时仍仅有 15 票。",
            table("spread", "AORTCWPQ", [("d04", "d06"), ("ay3", "d06")]),
            counters("spread", "AORT", "ay3 d04 d06", "ragged"),
            "d04 → d06 在四组短行中的独立节时只有 T 超过门槛。A、O、R、T 的 VMEM 读指令数不变，但 TCC_MISS 分别增加 53117、53060、53121、53049 次。分散采样的访存局部性变差，与这一观察相符。d06 相对 ay3 的完整收益包含四位合并等改动。",
            "[设备时间戳](../evidence/spread_critical.csv) · [正确性复核](../evidence/spread_checks/window.log) · [复用](../evidence/spread_checks/reuse.log)",
            "## 外部版本 bd2 交叉验证",
            "[bd2](../patches/ay3-bd2.diff) 与 ay3 保留相同的修复路径。仅在长行检查整个 float4，成对比较原始比特。只有完整向量的两个 64 位值都相等且未触及左填充时才直接累计 4 项。其余逐项判断。L 为 144 行、最大长度 819200，J 每 16 项含一次扰动，C 的前缀有 8192 项扰动。以下独立结果不计入 d 系列。",
            table("paired", "LJC", [("ay3", "bd2")]),
            "### 整个 wave 是否能跳过逐项访问",
            "[按输入重建](../tools/paired_model.py) 的计数只覆盖进入判等循环的完整向量。每个 wave 最多 64 个 float4，只有全部有效线程都命中才可以跳过整个逐项分支。命中数由输入公式推算，时间由 rocprof 记录。J 的扰动小于 2⁻¹²，转换为 FP16 后仍为 −1。如第 8 个 lane 的平台锚点或其后一项有非零扰动，该行走另一分支，不计入判等循环。L 和 C 的采样点在扰动前缀之后。",
            paired_table(),
            "L 的选择 VALU 少 2,701,584 条，J 多 2,689,533 条。三组的 VMEM 读指令均未变。C 的无 profiler 计时过线，但设备时间戳中的选择仅缩短 0.48 μs，完整跨度略增。此处不将 C 视为跨测法一致的收益。",
            counters("paired", "LJC", "ay3 bd2", "ragged"),
            "[设备时间戳](../evidence/paired_critical.csv) · [正确性复核](../evidence/paired_checks/window.log) · [复用](../evidence/paired_checks/reuse.log)",
        ]
    )
    Path("reports/combination.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
