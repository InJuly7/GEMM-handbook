"""Check independent ELF controls, HIP events and KDA phases."""

from pathlib import Path
import csv
import sys
import subprocess
import shutil
import tempfile
from hashlib import sha256
from statistics import median

sys.path.insert(0, "../empty")
from audit import idle, time_data, metric, diff, traces

p = Path("data")
names = "ck5 pad1 cp5 pad2 pad3 pad4".split()
phase_src = (
    Path("../empty/data/timed.cu")
    .read_text()
    .replace('strchr("PW",mode)', 'strchr("FMPQW",mode)')
)
assert (p / "phase.cu").read_text() == phase_src
with tempfile.TemporaryDirectory() as d:
    temp = Path(d)
    (temp / "src").mkdir()
    shutil.copy("../src/ck5.cu", temp / "src")
    subprocess.run(
        [sys.executable, "-B", Path("place_build.py").resolve()], cwd=d, check=True
    )
    for i in range(1, 5):
        n = f"pad{i}.cu"
        assert (temp / n).read_bytes() == (Path("../src") / n).read_bytes()
files = {}
for f in ["build.sha", "config.sha", "pc.sha"]:
    for line in (p / f).read_text().splitlines():
        key, n = line.split()
        if n.startswith("/"):
            continue
        assert files.setdefault(n, key) == key
        if n.endswith(".so") or n in (
            "original",
            "timed",
            "place/isolated",
            "standard",
            "solo",
        ):
            if len(sys.argv) < 2:
                continue
            paths = [Path(sys.argv[1]) / n]
        else:
            paths = [Path("../..") / n, Path("..") / n, p / Path(n).name]
        assert any(
            a.is_file() and sha256(a.read_bytes()).hexdigest() == key for a in paths
        ), n
for line in Path("../single/data/build.sha").read_text().splitlines():
    k, n = line.split()
    if n in files:
        assert files[n] == k
subprocess.run([sys.executable, "-B", "verify_code.py", *sys.argv[1:]], check=True)
assert (p / "reuse.log").read_text().splitlines() == [
    f"{n} {files[n + '.so']} 48 85032960 ok" for n in names
]
for phase, reps, suite, modes in [(1, 3, "select", "FMPQW"), (2, 64, "empty", "PW")]:
    assert (p / (suite + ".log")).read_text().splitlines() == [
        f"verified phase {phase} repeats {reps} mode {m} count 0" for m in modes * 2
    ]


def header(n, m):
    rows = 48 if m == "B" else 856
    count = 15 if m == "B" else 850 if m in "CH" else 0
    return f"ok ./{n}.so {count} {rows * 2048} resource 62 27392 0 2 resource 61 18572 0 2 capacity {min(rows, 72)} blocks {rows}"


print(
    "| 阶段 | 输入 | " + " | ".join(names) + " | ck5→cp5 正 / 逆 | 平均 | A/A | 判定 |"
)
print("|---|---|" + "---:|" * 9 + "---|")
with open("comparisons.csv", "w") as f, open("stages.csv", "w") as s:
    writer = csv.writer(f)
    sw = csv.writer(s)
    writer.writerow(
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
    sw.writerow(["suite", "mode", "lib", "select", "repair"])
    for title, suite, seq, modes, r in [
        ("完整", "main", names, "FMPQWCH", 24),
        ("换序", "retest", "pad3 cp5 pad4 ck5 pad2 pad1".split(), "FMPQWCH", 36),
        ("选择", "select", "pad4 pad2 ck5 pad1 pad3 cp5".split(), "FMPQW", 24),
        ("空修复", "empty", names, "PW", 24),
    ]:
        d = p / suite
        idle(d / "status.log", 1 + 2 * len(modes))
        assert (d / "B.log").read_text().splitlines()[1:] == [
            header(n, "B") for n in seq
        ]
        for m in modes:
            v = time_data(d, m, seq, r, [f"mode {m} rows 856 "], True)
            stages = {n: [] for n in seq}
            for i, order in enumerate(["forward", "reverse"]):
                lines = (d / f"{order}-{m}.log").read_text().splitlines()
                assert lines[1:7] == [header(n, m) for n in seq[:: 1 - 2 * i]]
                for line in lines[-54:]:
                    _, n, _, a, b = line.split()
                    stages[Path(n).stem].append((float(a), float(b)))
            print(
                f"| {title} | [{m}]({d}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.3f}" for n in names)
                + " | "
                + diff(v, "ck5", "cp5")
                + " |"
            )
            for n in names:
                assert len(stages[n]) == 18
                sw.writerow([suite, m, n, *map(median, zip(*stages[n]))])
                for a in names:
                    if a == n:
                        continue
                    g, mean, aa, label = diff(v, a, n).split(" | ")
                    writer.writerow(
                        [
                            suite,
                            m,
                            a,
                            n,
                            metric(v, a),
                            metric(v, n),
                            *g.split(" / "),
                            mean,
                            aa,
                            label,
                        ]
                    )
idle(p / "status.log", 15)
assert (p / "exit.log").read_text() == (p / "profile.log").read_text() == "OK\n"
for m in "FMPQWCH":
    for task in ["stamp", "pmc"]:
        assert [
            s
            for s in (p / m / (task + ".log")).read_text().splitlines()
            if s.startswith("ok ./")
        ] == [header(n, m) for n in names]
traces(names, {m: m for m in "FMPQWCH"}, {})
with open("counts.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["mode", "lib", "stage", "vmem_rd", "vmem_wr", "lds", "valu"])
    for m in "FMPQWCH":
        for i, row in enumerate(csv.DictReader((p / m / "metrics.csv").open())):
            w.writerow(
                [
                    m,
                    names[i // 2],
                    ["select", "repair"][i % 2],
                    *[
                        int(row["SQ_INSTS_" + k])
                        for k in ("VMEM_RD", "VMEM_WR", "LDS", "VALU")
                    ],
                ]
            )
