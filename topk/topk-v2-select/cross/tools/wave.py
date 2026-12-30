"""Compare one-wave coverage checks independently from the selection kernel."""

from hashlib import sha256
from pathlib import Path
from statistics import median
import re
from route import counts, data, edges
from followup import table
from overview import verdict

names = ["bn1", "f01", "f02", "f03", "bn4"]


def verify_positions():
    # Once the compressed logical row reaches this check, the shorter repair path
    # has already handled lengths below 4096, and padded length is <= 3*4096.
    checked = 0
    for pad in range(4):
        for length in range(4096, 12289 - pad):
            for j in range(4):
                pivot = (2 * j + 1) * (length // 8)
                start = ((pivot + pad) & ~3) - pad
                assert 0 <= start <= pivot <= start + 3 and pivot + 64 <= length
                assert (start + pad) % 4 == 0
                checked += 1
    print("aligned probe windows", checked)


def diagnostic():
    d = Path("evidence/probe_edge")
    assert (d / "exit.log").read_text() == "OK\n"
    assert re.search(
        r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%", (d / "status.log").read_text(), re.M
    )
    paths = (d / "files.sha").read_text().splitlines()
    assert len(paths) == 4
    for row in paths:
        key, p = row.split()
        p = Path(p)
        assert (
            sha256((p if p.exists() else Path("..") / p).read_bytes()).hexdigest()
            == key
        )
    log = iter((d / "measure.log").read_text().splitlines())
    assert "pci_bus_id=192," in next(log)
    for n in names:
        key = Path(f"evidence/wave/{n}.sha").read_text().splitlines()[1].split()[0]
        assert next(log) == n + " " + key
    lines = [
        "| 第 32 个命中项 | 上沿总数 | 原 / 对齐通过行 | bn1 | f01 | f02 | f03 | bn4 | bn1 → bn4 正 / 逆 | A/A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, txt, old, new in [
        ("old", "旧窗口尾部", 432, 108),
        ("new", "新窗口头部", 0, 324),
        ("both", "重叠部分", 432, 432),
        ("neither", "两个窗口外", 0, 0),
    ]:
        for k in (2046, 3072):
            status = next(log)
            assert status == f"checked {group} {k} {old} {new} 884736", status
            vals = {(o, n, r): [] for o in range(2) for n in names for r in range(2)}
            for o in range(2):
                for rnd in range(13):
                    for a in range(2):
                        for n in names[:: 1 - 2 * o]:
                            tag, val = next(log).rsplit(" ", 1)
                            r = (a + rnd) % 2
                            assert (
                                tag == f"time {group} {k} {o} {rnd} {r} {n}"
                                and 0 < float(val) < 1e6
                            )
                            vals[o, n, r].append(float(val))
            med = {k: median(v) for k, v in vals.items()}
            gain = " / ".join(
                f"{1 - med[o, 'bn4', 0] / med[o, 'bn1', 0]:+.2%}" for o in range(2)
            )
            noise = max(
                abs(med[o, n, 1] / med[o, n, 0] - 1)
                for o in range(2)
                for n in ["bn1", "bn4"]
            )
            us = " | ".join(
                f"{median(vals[0, n, 0] + vals[1, n, 0]):.2f}" for n in names
            )
            lines.append(
                f"| {txt} | {k} | {old} / {new} | {us} | {gain} | {noise:.2%} |"
            )
    assert next(log, None) is None
    print(
        "probe edge", 8 * 432 * 2048, "indices per library, samples", 8 * 2 * 13 * 2 * 5
    )
    return "\n".join(lines)


def repeat():
    d = Path("evidence/wave_repeat")
    base = Path("evidence/wave")
    assert (d / "exit.log").read_text() == "OK\n"
    assert (
        len(
            re.findall(
                r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
                (d / "status.log").read_text(),
                re.M,
            )
        )
        == 13
    )
    libs = ["f01", "bn4", "bn1"]
    digests = dict(
        line.split()[::-1] for line in (d / "files.sha").read_text().splitlines()
    )
    for script in ["tools/wave_repeat.sh", "tools/test.sh", "tools/idle.sh"]:
        p = Path(script)
        assert (
            digests[script]
            == sha256((p if p.exists() else Path("..") / p).read_bytes()).hexdigest()
        )
    assert digests["bench"] + "  bench" in (base / "env.log").read_text().splitlines()
    for n in libs:
        assert (
            digests[n + ".so"]
            == (base / f"{n}.sha").read_text().splitlines()[1].split()[0]
        )
    out = [
        "| 输入 | 候选 | bn1 → 候选 μs | 正序 | 逆序 | 平均 | A/A | 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in "FHPCJL":
        samples = {(o, n, r): [] for o in range(2) for n in libs for r in range(2)}
        for o, order in enumerate(["forward", "reverse"]):
            seq = libs[:: 1 - 2 * o]
            log = iter((d / f"{order}-{m}.log").read_text().splitlines())
            ref = (base / f"{order}-{m}.log").read_text().splitlines()
            assert next(log) == ref[0]
            for n in seq:
                ok = next(log)
                assert ok.startswith(f"ok ./{n}.so ") and ok in ref
            for t in range(31):
                for a in range(2):
                    for n in seq:
                        tag, v = next(log).rsplit(" ", 1)
                        r = (t + a) % 2
                        assert tag == f"time ./{n}.so {t} {r}" and 0 < float(v) < 1e6
                        samples[o, n, r].append(float(v))
            for t in range(9):
                for n in seq:
                    assert next(log).startswith(f"stage ./{n}.so {t} ")
            assert next(log, None) is None
        med = {k: median(v) for k, v in samples.items()}
        full = {n: median(samples[0, n, 0] + samples[1, n, 0]) for n in libs}
        for n in libs[:2]:
            noise = max(
                abs(med[o, k, 1] / med[o, k, 0] - 1)
                for o in range(2)
                for k in ["bn1", n]
            )
            a, b = [1 - med[o, n, 0] / med[o, "bn1", 0] for o in range(2)]
            g = (a + b) / 2
            label = verdict(
                dict(
                    passed=str(g > 0.005 and min(a, b) > noise),
                    mean=g,
                    forward=a,
                    reverse=b,
                    noise=noise,
                )
            )
            out.append(
                f"| [{m}](../evidence/wave_repeat/forward-{m}.log) | [{n}](../evidence/wave_repeat/reverse-{m}.log) | {full['bn1']:.2f} → {full[n]:.2f} | {a:+.3%} | {b:+.3%} | {g:+.3%} | {noise:.3%} | {label} |"
            )
    print("repeat HIP event samples", 31 * 2 * 2 * 3 * 6)
    return "\n".join(out)


def main():
    verify_positions()
    clocks = {(r["mode"], r["version"]): r for r in data("wave_critical")}
    asm = {(r["version"], r["stage"]): r for r in data("isa")}
    assert len({asm[n, "ragged"]["signature"] for n in names}) == 1
    rows = [
        "| 输入 | 库 | 溢出行 | 选择 / 修复 μs | VMEM 读 | VALU | LDS 指令 | VGPR | 静态宽读 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sizes = {
        r["mode"]: int(r["overflow"])
        for r in data("times")
        if r["batch"] == "wave" and r["version"] == "bn1"
    }
    for m in "FHPCJL":
        e = edges["wave", m, "bn1", "bn4"]
        print("bn1 bn4", m, verdict(e))
        for n in names:
            a = asm[n, "repair"]
            k = clocks[m, n]
            c = counts["wave", m, n, "repair"]
            vals = " | ".join(
                f"{int(c[key]):,}"
                for key in ["SQ_INSTS_VMEM_RD", "SQ_INSTS_VALU", "SQ_INSTS_LDS"]
            )
            rows.append(
                f"| [{m}](../evidence/wave/pmc-{m}/metrics.csv) | [{n}](../evidence/wave/{n}.s.gz) | {sizes[m]} | {float(k['select_us']):.2f} / {float(k['repair_us']):.2f} | {vals} | {a['vgpr']} | {a['wide']} |"
            )
    assert sizes["F"] == sizes["P"] == 0
    for m, rows_hit in [("H", 850), ("C", 850), ("L", 144)]:

        def ctr(n, field):
            return int(counts["wave", m, n, "repair"][field])

        for n, delta in zip(names, [0, 60, 60, 60, 63]):
            assert (
                ctr("bn1", "SQ_INSTS_VMEM_RD") - ctr(n, "SQ_INSTS_VMEM_RD")
                == rows_hit * delta
            )
            assert ctr(n, "SQ_INSTS_LDS") - ctr("bn1", "SQ_INSTS_LDS") == rows_hit * (
                0 if n == "bn1" else 17
            )
    lines = [
        "# 单波采样对缓存修复的影响",
        "[入口](../README.md) · [两序原始记录](wave.md) · [KDA](../evidence/wave_critical.csv) · [完整计数](../evidence/counters.csv)",
        "S3 卡 6，主程序仍为 ak2。按 ak2、bn1、bn4、f01、f02、f03 加载，再逆序复测。每序 13 轮，完整 TopK 使用无 profiler 的 HIP event。每序分别计算中位数之比，平均节时超过 0.5% 且两个顺序均超过 A/A 才记提速。时间单位 μs。",
        "**首批六组完整时间均持平。** 重点输入 F、H、P 的分序平均节时分别为 +0.23%、+0.23%、−0.13%。C 为 +0.32%。bn4 没有越过 0.5% 门槛，保留作实验对照。",
        "## 整体与对照",
        table("wave", "FHPCJL", [("bn1", "bn4")]),
        "F 是 2048 个等距胜者，P 是开头 2048 项获胜，两者都没有溢出行。修复仍启动，但不会进入窗口采样。H 和 C 各有 850 行溢出。J 有间隔扰动，L 的最长行是 819200。五版选择汇编哈希完全相同。",
        "## 单波采样与读取方式的消融",
        "[f01](../patches/bn1-f01.diff) 保持 bn1 的四次标量读取和样本位置，仅前 64 个线程采样。线程 0 将比较结果写入共享内存，复用直方图清零后的同步。这也意味着未通过估算时仍要清零并同步。",
        "[f02](../patches/f01-f02.diff) 移动每段的起点，最多向前 3 项。[f03](../patches/f02-f03.diff) 在相同的四个窗口内按每线程连续四项分配标量读取。[bn4](../patches/f03-bn4.diff) 使用显式对齐向量读取。bn4 为外部冻结文件，另三版是独立消融。",
        table(
            "wave",
            "HCL",
            [("bn1", "f01"), ("f01", "f02"), ("f02", "f03"), ("f03", "bn4")],
        ),
        "C 的 bn1 → f01 单点在本批节时 0.82%，但 H 未过线，下方单独复测。C 的 f03 → bn4 在两序方向相反，无法单独确认显式宽读收益。",
        "## 分段和计数",
        "选择和修复来自独立的 rocprof 设备时间戳。后三种指令数为修复内核的 HCU 动态计数。静态宽读是整段修复汇编中 global_load_dwordx4 的条数，VMEM 指令数不能直接换算为输入字节数。",
        "\n".join(rows),
        "原版 16 个 wave 各发出 4 条采样读取。f01 至 f03 只由一个 wave 发出 4 条，bn4 显式宽读后为 1 条。C、H 的实测差值各为 850 × 63 = 53550 条。单波共享判断增加每块 17 条 LDS 指令，共增加 14450 条。H 的 TCC_MISS 为 541975 → 541980，不能把读取指令下降视为同等的显存流量下降。",
        "H 的设备修复时间为 124.96 → 121.84 μs，C 为 127.20 → 121.92 μs，分别缩短 3.12 和 5.28 μs。两组独立 HIP event 未观察到超过门槛的整核节时。F、P 的修复 VMEM 读指令为 0。",
        "## 窗口起点移动的边界",
        "对压缩长度 4096 到 12288 且长度加填充不大于 12288 的全部组合检查了四段窗口的范围与对齐。切点加填充按 4 对齐，跳过长度是 4 的倍数，因此对齐的四项不会跨过删除区间。",
        "[独立驱动](../tools/probe_edge.py) 每组 432 行、原始长度 32768，起点循环 0 到 7。先核对真实队列、切点、输入和稳定排序，之后用设备事件计时。每行压缩后有 8196 项，要从阈值桶取 2047 项。样本中 31 项命中时跳过缓存，32 项命中时尝试缓存。表中通过行数由实际压缩元数据和采样坐标计算。2046 项不足以满足目标，3072 项足够。压力测试与标准输入分列。",
        diagnostic(),
        "起点对齐有双向影响。上沿只有 2046 项时，新窗口多出的 324 行会尝试缓存，随后仍需回退。bn4 的两序时间增加 10.79% 和 11.03%，f01 保留原位置后没有出现同等增幅。反向构造把最后一个命中项放在旧窗口尾部，且上沿有 3072 项，此时少 324 行通过，时间增加 8.58% 和 8.69%。f01 → f02 的耗时变化已基本复现这两个现象。这里只验证合成输入的敏感性，线上触发频率未知。",
        "## 三库复测",
        "冻结相同主程序和库，将顺序改成 f01、bn4、bn1 及其逆序，输入顺序为 H、C、L、J、P、F。每序 31 轮。表内时间采用两序 A 样本的合并中位数，节时和 A/A 分序计算，标准与首批相同。本次只复测无 profiler 的整体时间。",
        repeat(),
        "bn4 在复测的 H、C 分别节时 1.122% 和 0.755%，首批这两项均未达到门槛。F、P、J、L 两批均持平。f01 在 C 上两批平均节时 0.816% 和 0.630%，都过线，但复测正序 0.438% 仅略高于 A/A 的 0.390%。保留 f01 为小幅优化候选，主线仍用 bn1。",
        "[压力测试原始计时](../evidence/probe_edge/measure.log) · [单文件编译](../evidence/wave_checks/standalone.log) · [窗口](../evidence/wave_checks/window.log) · [复用](../evidence/wave_checks/reuse.log)",
    ]
    Path("reports/wave_analysis.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
