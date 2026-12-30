"""Check consecutive rows, decode logs and validate all events and ten-library traces."""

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
from audit import metric, diff, traces, idle

p = Path("data")
names = "cv4 cx3 cu0 cw4 cy0 cy1 cy2 cy3 cy4 cy5".split()
other = "cy1 cy4 cv4 cy3 cu0 cy5 cy0 cx3 cy2 cw4".split()


def time_data(d, m, seq):
    from collections import defaultdict

    times = defaultdict(list)
    for o, order in enumerate(["forward", "reverse"]):
        libs = seq[:: 1 - 2 * o]
        lines = (d / f"{order}-{m}.log").read_text().splitlines()
        assert f"mode {m} rows {432 if m.islower() else 856} " in lines[0]
        assert len(lines) == 11 + 400 + 90
        it = iter(lines[11:])
        for t in range(20):
            for arm in range(2):
                for j in [0, 1, 9, 2, 8, 3, 7, 4, 6, 5][:: 1 if t < 10 else -1]:
                    n = libs[(j + t) % 10]
                    tag, value = next(it).rsplit(" ", 1)
                    assert (
                        tag == f"time ./{n}.so {t} {(arm + t) % 2}" and float(value) > 0
                    )
                    times[o, n, (arm + t) % 2].append(float(value))
        for t in range(9):
            for n in libs:
                assert next(it).startswith(f"stage ./{n}.so {t} ")
    return times


modes = "ICHXZ"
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
    (tmp / "moving").mkdir()
    shutil.copy("../moving/data/standard.cu", tmp / "moving/standard.cu")
    (tmp / "consecutive").mkdir()
    subprocess.run(
        [sys.executable, "-B", Path("drivers.py").resolve()], cwd=d, check=True
    )
    for driver in ["standard.cu"]:
        assert (tmp / "consecutive" / driver).read_bytes() == (p / driver).read_bytes()
    for manifest in ["build.sha", "config.sha"]:
        for line in (p / manifest).read_text().splitlines():
            key, n = line.split()
            if n.startswith("/"):
                continue
            assert files.setdefault(n, key) == key
            if n.endswith(".so") or n in [
                "original",
                "timed",
                "consecutive/standard",
                "consecutive/edges",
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
for old in ["tail", "single", "early", "finish", "proof", "widened", "moving"]:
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
assert len(attrs) == 20
for a in attrs:
    assert int(a["private"]) == 0
    assert (a["vgpr"], a["lds"]) == (
        ("62", "27392") if a["stage"] == "ragged" else ("34", "18568")
    )
dec = iter((p / "decode.log").read_text().splitlines())
with open("solved.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["mode", "rows", "shift_ints", *names])
    for mode in "prefix suffix mixed equal puncture".split():
        counts = {}
        for n in names:
            for shift in range(4):
                for size in [144, 72, 73, 47]:
                    m, lib, sh, sz, num, packed, status = next(dec).split()
                    assert (m, lib, int(sh), int(sz), status) == (
                        mode,
                        n,
                        shift,
                        size,
                        "ok",
                    )
                    expected = np.zeros(size, dtype=bool)
                    if n.startswith("cy") and mode != "puncture":
                        expected[:] = True
                        if mode == "mixed":
                            expected[2::3] = False
                    assert (
                        int(num) == expected.sum()
                        and packed == np.packbits(expected).tobytes().hex()
                    )
                    counts[n, shift, size] = int(num)
        for shift in range(4):
            for size in [144, 72, 73, 47]:
                w.writerow(
                    [mode, size, shift, *[counts[n, shift, size] for n in names]]
                )
assert next(dec, None) is None


def resources(n, m):
    rows = 432 if m.islower() else 48 if m == "B" else 856
    count = 15 if m == "B" else 850 if m in "CHZ" else 0 if m in "PW" else rows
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
    for suite, seq, letters in [
        ("main", names, modes),
        ("retest", other, "XHCIZ"),
        ("prefix", names, "I"),
    ]:
        td = p / suite
        base = "cx3"
        print(
            "\n| 输入 | "
            + " | ".join(seq)
            + f" | {base}→cy3 正 / 逆 | 平均 | A/A | 判定 |"
        )
        print("|---|" + "---:|" * 13 + "---|")
        idle(td / "status.log", 2 * len(letters) + 1)
        assert (td / "B.log").read_text().splitlines()[1:11] == [
            resources(n, "a" if letters.islower() else "B") for n in seq
        ]
        for m in letters:
            v = time_data(td, m, seq)
            stages = {n: [] for n in seq}
            for i, order in enumerate(["forward", "reverse"]):
                lines = (td / f"{order}-{m}.log").read_text().splitlines()
                assert lines[1:11] == [resources(n, m) for n in seq[:: 1 - 2 * i]]
                for line in lines[-90:]:
                    _, n, _, a, b = line.split()
                    stages[Path(n).stem].append((float(a), float(b)))
            print(
                f"| [{m}]({td}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.2f}" for n in seq)
                + " | "
                + diff(v, base, "cy3")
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
