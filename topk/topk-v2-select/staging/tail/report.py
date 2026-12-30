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
names = "bs3 cc3 ci0 ck3 ck5 g24".split()
assert (p / "exit.log").read_text() == (p / "profile.log").read_text() == "OK\n"
idle(p / "status.log", 19)
files = {}
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    (tmp / "empty").mkdir()
    (tmp / "tail").mkdir()
    shutil.copy("../order/driver.cu", tmp / "driver.cu")
    shutil.copy("../empty/data/timed.cu", tmp / "empty/timed.cu")
    records = subprocess.check_output(
        [sys.executable, "-B", Path("build.py").resolve()], cwd=td
    )
    assert records == (p / "records.txt").read_bytes()
    for manifest in ["build.sha", "config.sha"]:
        for line in (p / manifest).read_text().splitlines():
            key, name = line.split()
            if name.startswith("/"):
                continue
            assert files.setdefault(name, key) == key
            if name.endswith(".so") or name in (
                "original",
                "timed",
                "tail/solo",
                "tail/edge",
            ):
                if len(sys.argv) < 2:
                    continue
                paths = [Path(sys.argv[1]) / name]
            else:
                paths = [
                    tmp / name,
                    Path("..") / name,
                    Path(name).name,
                    p / Path(name).name,
                ]
            assert any(
                Path(q).is_file() and sha256(Path(q).read_bytes()).hexdigest() == key
                for q in paths
            ), name
    for line in Path("../ahead/data/build.sha").read_text().splitlines():
        k, n = line.split()
        if n in ("cc3.so", "bs3.so", "ci0.so", "g24.so", "original"):
            assert files[n] == k
for test, size, tail in [
    ("check_outputs", 1064960, "143 143 24 24"),
    ("window", 1720320, "75 75 280 280"),
]:
    lines = (p / (test + ".log")).read_text().splitlines()
    assert "pci_bus_id=192," in lines[0] and lines[1].endswith(str(size))
    assert lines[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
lines = (p / "meta.log").read_text().splitlines()
assert len(lines) == 48
for line, (m, n) in zip(lines, ((m, n) for m in "abcdefgh" for n in names)):
    base = [8188, 8192, 12284, 12288][(ord(m) - 97) % 4]
    assert (
        line
        == f"{m} {n} {base + 1} {base + 4} {432 if base < 8192 else 0} {432 if base < 12288 else 0} 884736"
    ), line

print(
    "| 组别 | 输入 | " + " | ".join(names) + " | ci0→ck5 正 / 逆 | 平均 | A/A | 判定 |"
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
        ("standard", "常规", "CHDJPWLZF"),
        ("retest", "换序", "HC"),
        ("edges", "边界", "abcdefgh"),
    ]:
        d = p / phase
        idle(d / "status.log", 1 + 2 * len(modes))
        seq = "ck3 ci0 g24 cc3 bs3 ck5".split() if phase == "retest" else names
        for m in modes:
            rows = 432 if m.islower() else 144 if m == "L" else 856
            count = 0 if m in "PWF" else 850 if m in "CHZ" else rows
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
                        f".so {count} {rows * 2048} resource 62 27392 0 2 resource {64 if n == 'bs3' else 61} 18572 0 2 capacity 72 blocks {rows}"
                    )
            print(
                f"| {title} | [{m}]({d}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.2f}" for n in names)
                + " | "
                + diff(v, "ci0", "ck5")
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
traces(names, {m: m for m in "CHabcdeg"}, {})
