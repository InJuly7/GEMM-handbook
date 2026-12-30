"""Rebuild 8 inputs, decode logs and validate all events and nine-library traces."""

from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
import csv
import tempfile
import subprocess
import shutil
from statistics import median

sys.path.insert(0, "../empty")
from audit import time_data, metric, diff, traces, idle

p = Path("data")
first = "cq1 cu0 cv4 cw0 cw1 cw2".split()
second = "cq1 cu0 cv4 cw3 cw4 cw5".split()
names = first + second[3:]
modes = "CHIefgac"
idle(p / "status.log", 2 + 2 * len(modes))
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
for old in ["tail", "single", "early", "finish", "proof"]:
    for line in Path("../" + old + "/data/build.sha").read_text().splitlines():
        key, n = line.split()
        if n in files:
            assert files[n] == key
for test, size, tail in [
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    lines = (p / (test + ".log")).read_text().splitlines()
    assert "pci_bus_id=192," in lines[0] and lines[1].endswith(str(size))
    assert lines[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
subprocess.run([sys.executable, "-B", "verify_isa.py"], check=True)
attrs = list(csv.DictReader(Path("isa.csv").open()))
assert len(attrs) == 18
for a in attrs:
    assert int(a["private"]) == 0
    assert (a["vgpr"], a["lds"]) == (
        ("62", "27392") if a["stage"] == "ragged" else ("34", "18568")
    )
dec = iter((p / "decode.log").read_text().splitlines())
with open("solved.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["mode", "rows", "shift_ints", *names])
    for mode in "xyzacefg":
        counts = {}
        for n in names:
            for shift, size in enumerate([432, 72, 73, 47]):
                m, lib, sh, sz, num, packed, status = next(dec).split()
                assert (m, lib, int(sh), int(sz), status) == (
                    mode,
                    n,
                    shift,
                    size,
                    "ok",
                )
                hits = np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8))
                assert (
                    len(hits) == 8 * ((size + 7) // 8)
                    and not hits[size:].any()
                    and hits.sum() == int(num)
                )
                if not shift:
                    full = hits
                assert np.array_equal(hits[:size], full[:size])
                if n == "cq1":
                    assert not hits.any()
                if mode == "x" and n != "cq1":
                    assert np.array_equal(np.flatnonzero(hits), np.arange(0, size, 2))
                counts[n, shift] = int(num)
        for shift, size in enumerate([432, 72, 73, 47]):
            w.writerow([mode, size, shift, *[counts[n, shift] for n in names]])
assert next(dec, None) is None


def resources(n, m):
    rows = 432 if m.islower() else 48 if m == "B" else 856
    count = 15 if m == "B" else 850 if m in "CH" else 0 if m in "PW" else rows
    repair = "34 18568"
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
        ("second", second, "CHI", 24),
        ("first", first, "CHI", 24),
        ("e2", second, "acefg", 24),
        ("e1", first, "acefg", 24),
    ]:
        td = p / suite
        base = "cv4" if seq == second else "cu0"
        print(
            "\n| 输入 | "
            + " | ".join(seq)
            + f" | {base}→{seq[3]} 正 / 逆 | 平均 | A/A | 判定 |"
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
                + diff(v, base, seq[3])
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
    w.writerow(
        [
            "mode",
            "lib",
            "kernel",
            "vmem_rd",
            "vmem_wr",
            "lds",
            "valu",
            "conflicts",
            "wait_lds",
            "miss",
        ]
    )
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
                    int(row["SQ_LDS_BANK_CONFLICT"]),
                    int(row["SQ_WAIT_INST_LDS"]),
                    sum(int(v) for k, v in row.items() if k.startswith("TCC_MISS[")),
                ]
            )
sys.stdout.flush()
subprocess.run([sys.executable, "-B", "risk_audit.py"], check=True)
idle(p / "pairs.status", 1)
assert (p / "pairs.log").read_text() == "OK\n"
for line in (p / "pairs.sha").read_text().splitlines():
    k, n = line.split()
    assert sha256((Path("../..") / n).read_bytes()).hexdigest() == k
lines = iter((p / "pairs.txt").read_text().splitlines())
for sign in (-1, 1):
    results = {}
    for n in names:
        for shift in range(4):
            line = next(lines).split()
            assert line[:3] == [str(sign), n, str(shift)] and line[-1] == "ok"
            counts = list(map(int, line[3:-1]))
            assert len(counts) == 6 and all(0 <= i <= 72 for i in counts)
            assert results.setdefault(n, counts) == counts
    assert results["cq1"] == [0] * 6
    assert results["cw0"] == results["cw2"] and results["cw3"] == results["cw5"]
assert next(lines, None) is None
