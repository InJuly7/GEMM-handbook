"""Validate a six-library event rotation, independent phases and timestamp launches."""

from pathlib import Path
import sys
import gzip
import csv
import re
from hashlib import sha256
from statistics import median

sys.path.insert(0, "../../sparse/tools")
sys.path.insert(
    0, "../../../../third-party/kda/engine/skills/engine-profiling/tools/steady"
)
from paired import time_data, metric, diff, idle
from crit_path import attribute

p = Path("data")
names = "bs3 ci0 g35 g34 cc3 g36".split()
blocks = {"g35": 144, "g36": 432}
labels = {m: m for m in "PWCD"}


def verify():
    files = {}
    for f in ("build.sha", "config.sha", "reuse.sha"):
        for line in (p / f).read_text().splitlines():
            key, name = line.split()
            if name.startswith("/"):
                continue
            assert files.setdefault(name, key) == key
            if name.endswith(".so") or name in (
                "standard",
                "original",
                "solo",
                "timed",
            ):
                if len(sys.argv) == 1:
                    continue
                choices = [Path(sys.argv[1]) / name]
            else:
                choices = [
                    Path("../..") / name,
                    Path("..") / name,
                    Path("../packed") / name,
                    Path(name).name,
                    p / Path(name).name,
                ]
            assert any(
                Path(x).is_file() and sha256(Path(x).read_bytes()).hexdigest() == key
                for x in choices
            ), name
    for line in Path("../ahead/data/build.sha").read_text().splitlines():
        key, name = line.split()
        if name in ["ci0.so", "cc3.so", "bs3.so", "original"]:
            assert files[name] == key
    idle(p / "status.log", 10)
    idle(p / "reuse.status", 1)
    for name in ["exit.log", "profile.log", "done.log"]:
        assert (p / name).read_text() == "OK\n"
    for test, size, tail in [
        ("check_outputs", 1064960, "143 143 24 24"),
        ("window", 1720320, "75 75 280 280"),
    ]:
        lines = (p / (test + ".log")).read_text().splitlines()
        assert "pci_bus_id=192," in lines[0] and lines[1].endswith(str(size))
        assert lines[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
    assert (p / "reuse.log").read_text().splitlines() == [
        f"{n} {files[n + '.so']} 24 42516480 ok" for n in names
    ]
    for phase, reps in [(1, 3), (2, 64)]:
        assert (p / f"phase{phase}.log").read_text().splitlines() == [
            f"verified phase {phase} repeats {reps} mode {m} count 0" for m in "PWPW"
        ]


def events():
    verify()
    print(
        "| 阶段 | 输入 | "
        + " | ".join(names)
        + " | bs3→ci0 正 / 逆 | 平均 | A/A | 判定 |"
    )
    print("|---|---|" + "---:|" * 9 + "---|")
    with open("comparisons.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "phase",
                "mode",
                "base",
                "child",
                "base_us",
                "child_us",
                "forward",
                "reverse",
                "mean",
                "AA",
                "result",
            ]
        )
        for phase, title, modes in [
            ("t0", "完整", "PWFQCHDJ"),
            ("t1", "仅选择", "PW"),
            ("t2", "仅空修复", "PW"),
            ("retest", "完整换序", "WP"),
        ]:
            d = p / phase
            idle(d / "status.log", 1 + 2 * len(modes))
            seq = "ci0 cc3 bs3 g36 g34 g35".split() if phase == "retest" else names
            for m in modes:
                count = 0 if m in "PWFQ" else 850 if m in "CH" else 856
                v = time_data(
                    d,
                    m,
                    seq,
                    36 if phase == "retest" else 24,
                    [f"mode {m} rows 856 "],
                    True,
                )
                for order in ["forward", "reverse"]:
                    for line in (d / f"{order}-{m}.log").read_text().splitlines()[1:7]:
                        n = Path(line.split()[1]).stem
                        assert (
                            f".so {count} 1753088 resource 62 27392 0 2 resource "
                            in line
                        )
                        assert line.endswith(
                            f" {64 if n == 'bs3' else 61} 18572 0 2 capacity 72 blocks {blocks.get(n, 856)}"
                        )
                print(
                    f"| {title} | [{m}]({d}/forward-{m}.log) | "
                    + " | ".join(f"{metric(v, n):.3f}" for n in names)
                    + " | "
                    + diff(v, "bs3", "ci0")
                    + " |"
                )
                for a in names:
                    for b in names:
                        if a == b:
                            continue
                        g, avg, aa, result = diff(v, a, b).split(" | ")
                        w.writerow(
                            [
                                phase,
                                m,
                                a,
                                b,
                                metric(v, a),
                                metric(v, b),
                                *g.split(" / "),
                                avg,
                                aa,
                                result,
                            ]
                        )


if __name__ == "__main__":
    events()


def traces(names=names, labels=labels, blocks=blocks):
    print(
        "\n| 输入 | 版本 | 选择 μs | 修复 μs | VMEM 读 | VMEM 写 | LDS | VALU | TCC 命中 | TCC 未命中 |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    with open("packets.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "mode",
                "library",
                "index",
                "span_ns",
                "select_ns",
                "repair_ns",
                "idle_ns",
                "overlap_ns",
            ]
        )
        for m in labels:
            folder = p / m
            for task in ("stamp", "pmc"):
                log = (folder / f"{task}.log").read_text()
                assert not re.search(
                    r"terminated by signal|segmentation fault|\[error\]|corrupted|traceback|error:",
                    log,
                    re.I,
                )
                assert re.findall(r"^ok ./([a-z0-9]+)\.so ", log, re.M) == names
                if task == "stamp":
                    assert (
                        re.findall(r"^time ./([a-z0-9]+)\.so", log, re.M) == names * 8
                    )
                else:
                    assert "HIP_PROF:finish" in log
            launches = (
                [n for n in names for _ in range(6)]
                + [n for n in names * 8 for _ in range(3)]
                + names * 9
            )
            with gzip.open(folder / "trace.csv.gz", "rt") as gz:
                events = list(csv.DictReader(gz))
            assert (
                len(events) == 78 * len(names)
                and len({(e["pid"], e["queue-id"], e["gpu-id"]) for e in events}) == 1
            )
            captures = {n: [] for n in names}
            obj = {}
            for i, n in enumerate(launches):
                start = int(events[2 * i]["BeginNs"])
                ops = []
                for j, event in enumerate(events[2 * i : 2 * i + 2]):
                    name = ["ragged", "repair"][j]
                    assert (
                        f"topk_{name}_kernel" in event["KernelName"]
                        and event["grd"]
                        == str(
                            1024
                            * (
                                432
                                if m.islower()
                                else 856
                                if j == 0
                                else blocks.get(n, 856)
                            )
                        )
                        and event["wgr"] == "1024"
                    )
                    assert event["obj"] == obj.setdefault((n, j), event["obj"])
                    a, b = int(event["BeginNs"]) - start, int(event["EndNs"]) - start
                    assert (
                        0 <= a < b
                        and event["gpu-id"] == "8"
                        and int(event["Index"]) == 2 * i + j
                    )
                    ops.append((a, b, name, event["queue-id"]))
                if 6 * len(names) <= i < 30 * len(names):
                    span, gap, cost, idle_ns, busy = attribute(ops)
                    assert (
                        gap == idle_ns
                        and busy == 0
                        and sum(cost.values()) + gap == span
                    )
                    overlap = max(0, ops[0][1] - ops[1][0])
                    assert overlap < 1000
                    w.writerow(
                        [m, n, i, span, cost["ragged"], cost["repair"], gap, overlap]
                    )
                    captures[n].append((cost["ragged"], cost["repair"]))
            assert len(set(obj.values())) == 2 * len(names)
            ctr = list(csv.DictReader((folder / "metrics.csv").open()))
            assert len(ctr) == 2 * len(names)
            for i, n in enumerate(names):
                assert (
                    "topk_ragged_kernel" in ctr[2 * i]["KernelName"]
                    and ctr[2 * i]["gpu-id"] == "6"
                )
                row = ctr[2 * i + 1]
                assert (
                    "topk_repair_kernel" in row["KernelName"] and row["gpu-id"] == "6"
                )
                assert len(captures[n]) == 24
                med = [median(v) / 1000 for v in zip(*captures[n])]
                vals = [
                    int(row["SQ_INSTS_" + k])
                    for k in ("VMEM_RD", "VMEM_WR", "LDS", "VALU")
                ]
                for k in ("TCC_HIT", "TCC_MISS"):
                    vals.append(
                        sum(int(v) for key, v in row.items() if key.split("[")[0] == k)
                    )
                    assert vals[-1] >= 0
                print(
                    f"| [{labels[m]}]({p}/{m}/metrics.csv) | [{n}]({p}/{m}/trace.csv.gz) | {med[0]:.2f} | {med[1]:.2f} | "
                    + " | ".join(map(str, vals))
                    + " |"
                )

    # Do not assign a marginal speedup to any record whose clocks overlap.
    pk = list(csv.DictReader(Path("packets.csv").open()))
    assert len(pk) == len(names) * len(labels) * 24
    alt = []
    for m in labels:
        for n in names:
            points = [x for x in pk if x["mode"] == m and x["library"] == n]
            assert len(points) == 24
            clean = [x for x in points if int(x["overlap_ns"]) == 0]
            assert len(clean) >= 20
            for field in ("select_ns", "repair_ns", "span_ns"):
                alt.append(
                    abs(
                        median(float(x[field]) for x in points)
                        - median(float(x[field]) for x in clean)
                    )
                    / 1000
                )
    print(
        f"\n时间戳交叠 {sum(int(x['overlap_ns']) > 0 for x in pk)} 对，最大 {max(int(x['overlap_ns']) for x in pk)} ns。剔除后，各版各组的分段与跨度中位数最大变化 {max(alt):.3f} μs。"
    )


if __name__ == "__main__":
    traces()
