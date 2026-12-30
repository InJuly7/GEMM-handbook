"""Rebuild 8 inputs, decode logs and validate all events and seven-library traces."""

from pathlib import Path
from hashlib import sha256
import sys
import csv
import tempfile
import subprocess
import shutil
from statistics import median

sys.path.insert(0, "../empty")
from audit import time_data, metric, diff, traces, idle

p = Path("data")
first = "cq1 cn0 cn1 cn3 cn5 ck5".split()
second = "ci0 cn3 cn5 cn0 cn1 cq1".split()
names = first + ["ci0"]
modes = "CHIDJPWabcdefgh"
idle(p / "status.log", 3 + 2 * len(modes))
assert (p / "exit.log").read_text() == (p / "profile.log").read_text() == "OK\n"
files = {}
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    for sub in ["tail", "empty"]:
        (tmp / sub).mkdir()
    shutil.copy("../order/driver.cu", tmp / "driver.cu")
    shutil.copy("../empty/data/timed.cu", tmp / "empty/timed.cu")
    records = subprocess.check_output(
        [sys.executable, "-B", Path("../tail/build.py").resolve()], cwd=d
    )
    assert records == Path("../tail/data/records.txt").read_bytes()
    for manifest in ["build.sha", "config.sha"]:
        for line in (p / manifest).read_text().splitlines():
            key, n = line.split()
            if n.startswith("/"):
                continue
            assert files.setdefault(n, key) == key
            if n.endswith(".so") or n in [
                "original",
                "timed",
                "tail/edge",
                "tail/solo",
            ]:
                if len(sys.argv) < 2:
                    continue
                paths = [Path(sys.argv[1]) / n]
            else:
                paths = [
                    tmp / n,
                    Path("../..") / n,
                    Path("../../cross") / n,
                    Path("..") / n,
                ]
            assert any(
                f.is_file() and sha256(f.read_bytes()).hexdigest() == key for f in paths
            ), n
for old in ["tail", "single"]:
    for line in Path("../" + old + "/data/build.sha").read_text().splitlines():
        key, n = line.split()
        if n in files:
            assert files[n] == key
for test, size, tail in [
    ("check_outputs", 1064960, "143 143 24 24"),
    ("window", 1720320, "75 75 280 280"),
]:
    lines = (p / (test + ".log")).read_text().splitlines()
    assert "pci_bus_id=192," in lines[0] and lines[1].endswith(str(size))
    assert lines[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
expect = []
for i, m in enumerate("abcdefgh"):
    low = [8189, 8193, 12285, 12289][i % 4]
    for n, k in [
        ("cn0", 8),
        ("cn1", 128),
        ("cn3", 8),
        ("cn5", 2048),
        ("ci0", 0),
        ("cq1", 0),
        ("ck5", 0),
    ]:
        for shift, size in enumerate([432, 72, 73, 47]):
            early = size if m in "abc" and k else 0
            expect.append(f"{m} {n} {k} {shift} {size} {early} {low} {low + 3} ok")
assert (p / "decode.log").read_text().splitlines() == expect


def resources(n, m):
    rows = 432 if m.islower() else 48 if m == "B" else 856
    count = 15 if m == "B" else 850 if m in "CH" else 0 if m in "PW" else rows
    repair = (
        "34 18568" if n == "cq1" else "64 18572" if n.startswith("cn") else "61 18572"
    )
    return f"ok ./{n}.so {count} {rows * 2048} resource 62 27392 0 2 resource {repair} 0 2 capacity {min(72, rows)} blocks {rows}"


with open("comparisons.csv", "w") as f, open("stages.csv", "w") as g:
    w = csv.writer(f)
    s = csv.writer(g)
    w.writerow(
        [
            "suite",
            "mode",
            "base",
            "test",
            "base_us",
            "child_us",
            "forward",
            "reverse",
            "mean",
            "AA",
            "label",
        ]
    )
    s.writerow(["suite", "mode", "lib", "selection", "repair"])
    for suite, seq, letters, rounds in [
        ("main", first, "CHIDJPW", 24),
        ("retest", second, "CHIDJPW", 24),
        ("edges", first, "abcdefgh", 24),
        ("edge2", second, "abcdefgh", 12),
    ]:
        td = p / suite
        base = seq[0]
        print(
            "\n| 输入 | "
            + " | ".join(seq)
            + f" | {base}→cn1 正 / 逆 | 平均 | A/A | 判定 |"
        )
        print("|---|" + "---:|" * 9 + "---|")
        idle(td / "status.log", 2 * len(letters) + 1)
        assert (td / "B.log").read_text().splitlines()[1:7] == [
            resources(n, "a" if letters.islower() else "B") for n in seq
        ]
        for m in letters:
            rows = 432 if m.islower() else 856
            v = time_data(td, m, seq, rounds, [f"mode {m} rows {rows} "], True)
            stages = {n: [] for n in seq}
            for i, order in enumerate(["forward", "reverse"]):
                lines = (td / f"{order}-{m}.log").read_text().splitlines()
                assert lines[1:7] == [resources(n, m) for n in seq[:: 1 - 2 * i]]
                for line in lines[-54:]:
                    _, n, _, a, b = line.split()
                    stages[Path(n).stem].append((float(a), float(b)))
            print(
                f"| [{m}]({td}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.2f}" for n in seq)
                + " | "
                + diff(v, base, "cn1")
                + " |"
            )
            for n in seq:
                assert len(stages[n]) == 18
                s.writerow([suite, m, n, *map(median, zip(*stages[n]))])
                for a in seq:
                    if n == a:
                        continue
                    split, gain, aa, label = diff(v, a, n).split(" | ")
                    w.writerow(
                        [
                            suite,
                            m,
                            a,
                            n,
                            metric(v, a),
                            metric(v, n),
                            *split.split(" / "),
                            gain,
                            aa,
                            label,
                        ]
                    )
for m in modes:
    for t in ("stamp", "pmc"):
        rows = [
            line
            for line in (p / m / (t + ".log")).read_text().splitlines()
            if line.startswith("ok ./")
        ]
        assert rows == [resources(n, m) for n in names]
traces(names, {m: m for m in modes}, {})
with open("counts.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["mode", "lib", "kernel", "vmem_rd", "vmem_wr", "lds", "valu", "miss"])
    for m in modes:
        records = list(csv.DictReader((p / m / "metrics.csv").open()))
        for i, row in enumerate(records):
            w.writerow(
                [
                    m,
                    names[i // 2],
                    ["select", "repair"][i % 2],
                    *[
                        int(row["SQ_INSTS_" + k])
                        for k in ["VMEM_RD", "VMEM_WR", "LDS", "VALU"]
                    ],
                    sum(int(v) for k, v in row.items() if k.startswith("TCC_MISS[")),
                ]
            )
sys.stdout.flush()
subprocess.run([sys.executable, "-B", "risk_audit.py"], check=True)
