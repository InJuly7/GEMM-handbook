"""Attribute the measured topk pairs on HCU 6 with KDA's interval engine."""

import gzip
from hashlib import sha256
import csv
import re
from pathlib import Path
from statistics import median
import sys

from results import ROOT, load_ok, write

engine = Path("../../third-party/kda/engine/skills/engine-profiling/tools/steady")
sys.path.insert(0, str(engine.resolve()))
from crit_path import attribute  # noqa: E402


def analyze(mode, isolated=None):
    folder = ROOT / "trace"
    variants = (
        "q09 s02 s09 s16 s29 s60 s66" if mode == "C" else "q09 r22 s40 s59 s60 s63 s66"
    ).split()
    tag = mode
    if isolated:
        folder = ROOT / "single"
        tag = isolated
        variants = [tag.split("-")[1]]
    log = (folder / (tag + ".log")).read_text()
    info = load_ok(log, mode)
    assert list(info) == variants and f"{78 * len(variants)} contexts collected" in log
    assert [s.split()[1:3] for s in log.splitlines() if s.startswith("stage ")] == [
        ["./" + v + ".so", str(t)] for t in range(9) for v in variants
    ]
    schedule = [s.split()[1][2:-3] for s in log.splitlines() if s.startswith("time ")]
    assert schedule == variants * 8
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
    for n, values in windows.items():
        assert len(values) == 24
        span, select, repair, gap = (median(col) / 1000 for col in zip(*values))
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


def verify():
    folder = ROOT / "trace"
    assert (folder / "exit.log").read_text().splitlines() == [m + " 0" for m in "CIORT"]
    assert (
        len(
            re.findall(
                r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
                (folder / "status.log").read_text(),
                re.M,
            )
        )
        == 5
    )
    expected = {}
    for sha in ROOT.glob("*/*.sha"):
        if (
            sha.stem in ["q09", "r22"]
            or sha.stem.startswith("s")
            and sha.stem[1:].isdigit()
        ):
            expected["./" + sha.stem + ".so"] = (
                sha.read_text().splitlines()[1].split()[0]
            )
    expected["bench"] = [
        r.split()[0]
        for r in (ROOT / "confirm/env.log").read_text().splitlines()
        if r.endswith("  bench")
    ][-1]
    expected["tools/trace.sh"] = sha256(Path("tools/trace.sh").read_bytes()).hexdigest()
    lines = (ROOT / "trace/files.sha").read_text().splitlines()
    assert len(lines) == 13
    for row in lines:
        key, path = row.split()
        assert expected[path] == key
    assert (
        sha256((engine / "crit_path.py").read_bytes()).hexdigest()
        == Path("tools/kda.sha").read_text().split()[0]
    )


def single():
    folder = ROOT / "single"
    specs = [("forward", n) for n in ("q09", "s29", "s66")] + [
        ("reverse", n) for n in ("s66", "s29", "q09")
    ]
    assert (folder / "exit.log").read_text().splitlines() == [
        f"{order}-{n} 0" for order, n in specs
    ]
    assert len(
        re.findall(
            r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
            (folder / "status.log").read_text(),
            re.M,
        )
    ) == len(specs)
    assert (folder / "profiler.sha").read_bytes() == (
        ROOT / "trace/profiler.sha"
    ).read_bytes()
    files = dict(
        reversed(line.split())
        for line in (ROOT / "trace/files.sha").read_text().splitlines()
    )
    files["tools/single.sh"] = sha256(Path("tools/single.sh").read_bytes()).hexdigest()
    actual = dict(
        reversed(line.split())
        for line in (folder / "files.sha").read_text().splitlines()
    )
    assert actual == {
        k: files[k]
        for k in ["bench", "./q09.so", "./s29.so", "./s66.so", "tools/single.sh"]
    }
    for order, n in specs:
        (row,) = analyze("C", f"{order}-{n}")
        yield dict(order=order, **row)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
    data = [r for m in "CIORT" for r in analyze(m)]
    write("critical.csv", data)
    isolated = list(single())
    write("single.csv", isolated)
    print("KDA isolated pairs", sum(r["pairs"] for r in isolated))
    print("KDA pairs", sum(r["pairs"] for r in data))
