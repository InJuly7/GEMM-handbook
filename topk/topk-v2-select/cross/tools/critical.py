"""Attribute the measured topk pairs on HCU 6 with KDA's interval engine."""

import gzip
from hashlib import sha256
import csv
import re
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path("../tools").resolve()))
import results as r
from results import ROOT, load_ok, write

engine = Path("../../../third-party/kda/engine/skills/engine-profiling/tools/steady")
sys.path.insert(0, str(engine.resolve()))
from crit_path import attribute  # noqa: E402


overlaps = []
sensitivity = []


def analyze(mode, variants, folder=ROOT / "trace", tag=None):
    tag = tag or mode
    log = (folder / (tag + ".log")).read_text()
    info = load_ok(log, mode, driver="ak2")
    assert list(info) == variants and f"{78 * len(variants)} contexts collected" in log
    assert [s.split()[1:3] for s in log.splitlines() if s.startswith("stage ")] == [
        ["./" + v + ".so", str(t)] for t in range(9) for v in variants
    ]
    schedule = [s.split()[1][2:-3] for s in log.splitlines() if s.startswith("time ")]
    assert schedule == variants * 8
    assert [s.split()[2:4] for s in log.splitlines() if s.startswith("time ")] == [
        [str(t), str((t + order) % 2)]
        for t in range(4)
        for order in range(2)
        for v in variants
    ]
    (cmd,) = [line for line in log.splitlines() if line.startswith("RPL: profiling ")]
    assert re.findall(r'"([^"]+)"', cmd)[1:] == [mode, "4"] + [
        "./" + n + ".so" for n in variants
    ]
    launches = (
        [v for v in variants for _ in range(6)]
        + [v for v in schedule for _ in range(3)]
        + variants * 9
    )
    with gzip.open(folder / (tag + ".csv.gz"), "rt") as f:
        events = list(csv.DictReader(f))
    assert len(events) == 2 * len(launches)
    assert len({r["pid"] for r in events}) == 1
    ops = []
    pkts = {}
    previous = -1
    for idx, row in enumerate(events):
        begin, end = int(row["BeginNs"]), int(row["EndNs"])
        assert 0 < begin < end
        if ops:
            assert begin > ops[-1][0] and end > ops[-1][1]
            if begin < ops[-1][1]:
                # Keep the raw packet boundaries. KDA clips a same-queue
                # successor to its predecessor's end. Also recompute without it.
                overlap = ops[-1][1] - begin
                assert idx % 2 == 1 and overlap < 1000, (tag, idx, overlap)
                measured = 6 * len(variants) <= idx // 2 < 30 * len(variants)
                overlaps.append(
                    dict(
                        batch=folder.name,
                        tag=tag,
                        mode=mode,
                        version=launches[idx // 2],
                        index=idx,
                        overlap_ns=overlap,
                        measured=measured,
                    )
                )
        if idx % 2 == 0:
            assert "<false, true>" in row["KernelName"]
        assert int(row["Index"]) == idx and int(row["queue-index"]) > previous
        previous = int(row["queue-index"])
        # rocprof uses HSA agent 8 for physical card 6 in this S3 container.
        assert (
            row["gpu-id"] == "8" and row["wave_size"] == "64" and row["wgr"] == "1024"
        )
        ver = launches[idx // 2]
        k = idx % 2
        label = ("ragged", "repair")[k]
        assert f"topk_{label}_kernel" in row["KernelName"]
        assert int(row["grd"]) == info[ver]["grid"][k] * 1024
        assert int(row["lds"]) == 512 * ((info[ver]["lds"][k] + 511) // 512)
        assert int(row["scr"]) == 0
        obj = row["obj"]
        assert obj == pkts.setdefault((ver, k), obj)
        ops.append((begin, end, ("select", "repair")[k], row["queue-id"]))
    assert len(set(pkts.values())) == 2 * len(variants)
    assert len({r[3] for r in ops}) == 1
    # Each library verifies once and warms up five times. There are 9
    # further launches per library for the independent split timings.
    assert len(ops) == 2 * len(variants) * (6 + 24 + 9)
    assert [r[2] for r in ops] == ["select", "repair"] * (len(ops) // 2)
    windows = {n: [] for n in variants}
    clean = {n: [] for n in variants}
    for i, n in enumerate(name for item in schedule for name in [item] * 3):
        lo = 2 * (len(variants) * 6 + i)
        origin = ops[lo][0]
        ks = [
            (t - origin, u - origin, label, queue)
            for t, u, label, queue in ops[lo : lo + 2]
        ]
        span, gap, cost, idle, busy = attribute(ks)
        assert busy == 0 and gap == idle and sum(cost.values()) + gap == span
        windows[n].append((span, cost["select"], cost["repair"], gap))
        if ks[0][1] <= ks[1][0]:
            clean[n].append(windows[n][-1])
        else:
            assert cost["repair"] == ks[1][1] - ks[0][1]
    for n, values in windows.items():
        assert len(values) == 24
        span, select, repair, gap = (median(col) / 1000 for col in zip(*values))
        assert len(clean[n]) >= 20
        alt = [median(col) / 1000 for col in zip(*clean[n])]
        sensitivity.append(
            dict(
                batch=folder.name,
                tag=tag,
                mode=mode,
                version=n,
                retained=len(clean[n]),
                clean_span_us=alt[0],
                clean_select_us=alt[1],
                clean_repair_us=alt[2],
                span_delta_us=round(alt[0] - span, 5),
                select_delta_us=round(alt[1] - select, 5),
                repair_delta_us=round(alt[2] - repair, 5),
            )
        )
        pct = 100 * sum(x[2] for x in values) / sum(x[0] for x in values)
        yield dict(
            mode=mode,
            version=n,
            pairs=len(values),
            span_us=span,
            select_us=select,
            repair_us=repair,
            gap_us=gap,
            repair_pct=round(pct, 3),
        )


def verify(variants, group="trace", modes="CIXDJ", csv_name="critical.csv"):
    folder = ROOT / group
    script = "tools/" + group + ".sh"
    assert (folder / "profiler.sha").read_bytes() == (
        ROOT / "trace/profiler.sha"
    ).read_bytes()
    assert (folder / "exit.log").read_text().splitlines() == [m + " 0" for m in modes]
    assert len(
        re.findall(
            r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
            (folder / "status.log").read_text(),
            re.M,
        )
    ) == len(modes)
    files = (folder / "files.sha").read_text().splitlines()
    expected = {
        "bench": "2a6b548a1ac81fe836eee2a541e1f1a8f8f9919094fb51544455fa44c543da44",
        script: sha256(Path(script).read_bytes()).hexdigest(),
    }
    for v in variants:
        r.sources[v] = Path("src") / (v + ".cu")
        (h,) = {
            p.read_text().splitlines()[1].split()[0]
            for p in ROOT.glob("*/" + v + ".sha")
        }
        expected["./" + v + ".so"] = h
    assert files == [digest + "  " + name for name, digest in expected.items()]
    assert (
        sha256((engine / "crit_path.py").read_bytes()).hexdigest()
        == Path("../tools/kda.sha").read_text().split()[0]
    )
    data = [row for m in modes for row in analyze(m, variants, folder)]
    write(csv_name, data)
    print("KDA pairs", sum(row["pairs"] for row in data))


def all_c(report):
    folder = ROOT / "all_c"
    ids = ["q09", "s66", "u3", "ak2"] + sorted(
        n for n in report.edges if n.startswith("b")
    )
    assert len(ids) == 46 and set(ids) == set(r.sources) - set(report.extended) - set(
        report.ay3_variants
        + report.imported
        + report.addons["fusion"]
        + report.addons["wave"]
    )
    assert (folder / "exit.log").read_text().splitlines() == ["forward 0", "reverse 0"]
    assert (
        len(
            re.findall(
                r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
                (folder / "status.log").read_text(),
                re.M,
            )
        )
        == 2
    )
    assert (folder / "profiler.sha").read_bytes() == (
        ROOT / "trace/profiler.sha"
    ).read_bytes()
    expected = {
        "bench": report.bench,
        "tools/all_c.sh": sha256(Path("tools/all_c.sh").read_bytes()).hexdigest(),
        "tools/idle.sh": sha256(Path("../tools/idle.sh").read_bytes()).hexdigest(),
    }
    for n in ids:
        (h,) = {
            p.read_text().splitlines()[1].split()[0]
            for p in ROOT.glob("*/" + n + ".sha")
        }
        expected["./" + n + ".so"] = h
    assert (folder / "files.sha").read_text().splitlines() == [
        v + "  " + k for k, v in expected.items()
    ]
    data = []
    for tag, order in (("forward", ids), ("reverse", ids[::-1])):
        for row in analyze("C", order, folder, tag):
            data.append(
                dict(order=tag, eligible=row["version"] not in report.rejected, **row)
            )
    assert len(data) == 2 * len(ids)
    write("all_c.csv", data)
    print("Per-version C pairs", sum(row["pairs"] for row in data))
    lookup = {(row["version"], row["order"]): row for row in data}
    lines = [
        "# 46 版 C 设备时间戳",
        "[路线](route.md) · [时间戳归因](../evidence/all_c.csv) · [正序](../evidence/all_c/forward.csv.gz) · [逆序](../evidence/all_c/reverse.csv.gz) · [库哈希](../evidence/all_c/files.sha)",
        "两进程分别按表序与逆序加载，均用原 ak2 主程序。每个进程 3588 次内核启动。去掉正确性、预热、独立分段计时后，每版每序取 24 对同队列调用。KDA 按设备时间戳给出中位数，单位 μs。表内两数按正序和逆序排列。总跨度包含间隙，分项独立取中位数。此表用于归因，性能筛选仍用无 profiler 的 HIP event。撤回版只在 C 输入下诊断，不纳入候选。",
        "| 源码 | 选择 | 修复 | 总跨度 | 间隙 | 资格 |\n|---|---:|---:|---:|---:|---|",
    ]
    for n in ids:
        fields = [
            " / ".join(f"{lookup[n, k][f]:.2f}" for k in ("forward", "reverse"))
            for f in ("select_us", "repair_us", "span_us", "gap_us")
        ]
        label = (
            "撤回"
            if n in report.rejected
            else "基线"
            if n not in report.edges
            else "实验"
        )
        lines[-1] += (
            f"\n| [{n}](../src/{n}.cu) | " + " | ".join(fields) + " | " + label + " |"
        )
    Path("reports/all_c.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    assert __debug__
    sys.path.insert(0, str(Path("tools").resolve()))
    import report

    verify(report.schedule["confirm"][1].split())
    all_c(report)
    verify(
        ["ak2", "b32"] + report.extended,
        "short_trace",
        "CAORTHDJIX",
        "extended_critical.csv",
    )
    verify(
        ["ak2", "ay3"] + report.combo,
        "combo_trace",
        "CAORTHDJIXF",
        "combo_critical.csv",
    )
    verify(
        report.schedule["prefix"][1].split(),
        "prefix_trace",
        "WPQ",
        "prefix_critical.csv",
    )
    for batch in report.addons:
        modes, names = report.schedule[batch]
        verify(names.split(), batch + "_trace", modes, batch + "_critical.csv")
    write("timestamp_overlaps.csv", overlaps)
    write("timestamp_sensitivity.csv", sensitivity)
    print(
        "timestamp overlaps",
        len(overlaps),
        "measured",
        sum(x["measured"] for x in overlaps),
        "max_ns",
        max(x["overlap_ns"] for x in overlaps),
    )
    for key in ("span", "select", "repair"):
        print(
            key,
            "max absolute clean median delta (us)",
            max(abs(r[key + "_delta_us"]) for r in sensitivity),
        )
