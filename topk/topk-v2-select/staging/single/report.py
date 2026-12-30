import sys
import csv
import tempfile
import subprocess
import shutil
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, "../empty")
from audit import idle, time_data, metric, diff, traces

p = Path("data")
names = "ck5 cq0 cq1 cq3 cq5 ci0".split()
assert (p / "exit.log").read_text() == (p / "profile.log").read_text() == "OK\n"
idle(p / "status.log", 16)
files = {}
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    (tmp / "empty").mkdir()
    (tmp / "tail").mkdir()
    shutil.copy("../order/driver.cu", tmp / "driver.cu")
    shutil.copy("../empty/data/timed.cu", tmp / "empty/timed.cu")
    records = subprocess.check_output(
        [sys.executable, "-B", Path("../tail/build.py").resolve()], cwd=td
    )
    assert records == (p / "../../tail/data/records.txt").read_bytes()
    (tmp / "single").mkdir()
    subprocess.run(
        [sys.executable, "-B", Path("boundary.py").resolve()], cwd=td, check=True
    )
    assert (tmp / "single/boundary.cu").read_bytes() == (p / "boundary.cu").read_bytes()
    assert (p / "boundary.log").read_text() == "OK\n"
    for manifest in ["build.sha", "config.sha", "boundary.sha"]:
        for line in (p / manifest).read_text().splitlines():
            key, name = line.split()
            if name.startswith("/"):
                continue
            assert files.setdefault(name, key) == key
            if name.endswith(".so") or name in (
                "original",
                "timed",
                "solo",
                "standard",
                "single/boundary",
            ):
                if len(sys.argv) < 2:
                    continue
                paths = [Path(sys.argv[1]) / name]
            else:
                paths = [
                    tmp / name,
                    Path("../..") / name,
                    Path("../../cross") / name,
                    Path("..") / name,
                    Path(name).name,
                    p / Path(name).name,
                ]
            assert any(
                Path(q).is_file() and sha256(Path(q).read_bytes()).hexdigest() == key
                for q in paths
            ), name
    for line in Path("../tail/data/build.sha").read_text().splitlines():
        k, n = line.split()
        if n in ("ck5.so", "ci0.so", "original", "timed"):
            assert files[n] == k
for test, size, tail in [
    ("check_outputs", 1064960, "143 143 24 24"),
    ("window", 1720320, "75 75 280 280"),
]:
    lines = (p / (test + ".log")).read_text().splitlines()
    assert "pci_bus_id=192," in lines[0] and lines[1].endswith(str(size))
    assert lines[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
lines = (p / "metadata.log").read_text().splitlines()
assert len(lines) == 48
for line, (m, n) in zip(lines, ((m, n) for m in "abcdefgh" for n in names)):
    base = [8188, 8192, 12284, 12288][(ord(m) - 97) % 4]
    assert (
        line
        == f"{m} {n} {base + 1} {base + 4} {432 if base < 8192 else 0} {432 if base < 12288 else 0} 884736"
    ), line

assert (p / "reuse.log").read_text().splitlines() == [
    f"{n} {files[n + '.so']} 48 85032960 ok" for n in names
]
for phase, reps in [(1, 3), (2, 64)]:
    assert (p / f"phase{phase}.log").read_text().splitlines() == [
        f"verified phase {phase} repeats {reps} mode {m} count 0" for m in "PWPW"
    ]
subprocess.run([sys.executable, "-B", "verify_isa.py"], check=True)
attrs = {}
with open("isa.csv") as f:
    for r in csv.DictReader(f):
        if r["stage"] == "repair":
            attrs[r["library"]] = f"{r['vgpr']} {r['lds']} 0"
assert set(attrs) == set(names)
print(
    "| 阶段 | 输入 | " + " | ".join(names) + " | ck5→cq1 正 / 逆 | 平均 | A/A | 判定 |"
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
        ("t0", "完整", "CHDJPW"),
        ("t1", "仅选择", "PW"),
        ("t2", "仅空修复", "PW"),
        ("retest", "完整换序", "WPHCJD"),
        ("edges", "临界", "abcdef"),
    ]:
        d = p / phase
        idle(d / "status.log", 1 + 2 * len(modes))
        seq = "cq5 ck5 ci0 cq1 cq0 cq3".split() if phase == "retest" else names
        b = (d / "B.log").read_text().splitlines()
        assert len(b) == 7 and "mode B rows 48" in b[0]
        for n, line in zip(seq, b[1:]):
            assert (
                line
                == f"ok ./{n}.so 15 98304 resource 62 27392 0 2 resource {attrs[n]} 2 capacity 48 blocks 48"
            )
        for m in modes:
            rows = 856
            count = 0 if m in "PWF" else 850 if m in "CHZ" else rows
            if phase == "edges":
                count = [72, 73, 850]["abcdef".index(m) % 3]
            v = time_data(
                d,
                m,
                seq,
                36 if phase == "retest" else 24,
                [f"mode {m} rows {rows} "],
                True,
            )
            for order in ["forward", "reverse"]:
                for line in (d / f"{order}-{m}.log").read_text().splitlines()[1:7]:
                    n = Path(line.split()[1]).stem
                    assert line.endswith(
                        f".so {count} {rows * 2048} resource 62 27392 0 2 resource {attrs[n]} 2 capacity 72 blocks {rows}"
                    )
            print(
                f"| {title} | [{m}]({d}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.3f}" for n in names)
                + " | "
                + diff(v, "ck5", "cq1")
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
traces(names, {m: m for m in "CHDJPW"}, {})
