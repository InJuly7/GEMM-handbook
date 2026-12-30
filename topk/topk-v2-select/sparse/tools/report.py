"""Run from sparse/. Optionally pass the directory of compiled libraries."""

import csv
import sys
import re
from pathlib import Path
from hashlib import sha256
from statistics import median
from collections import defaultdict

d = Path("evidence")
libs = ["bg1", "bq1", "bq4"]
assert all((d / f"{s}exit.log").read_text() == "OK\n" for s in ("", "verify-"))
files = {}
for key in ("build", "validate"):
    for line in (d / f"{key}.sha").read_text().splitlines():
        digest, name = line.split()
        p = Path(name)
        files[p.name] = digest
        if p.suffix == ".so" or name == "bench":
            if len(sys.argv) == 1:
                continue
            p = Path(sys.argv[1]) / p
        elif name == "src/bg1.cu":
            p = Path("../cross") / p
        elif not p.exists():
            p = Path("..") / p
        assert sha256(p.read_bytes()).hexdigest() == digest, p
for stem, count in [("", 3), ("stamps/", 3), ("verify-", 1)]:
    assert (
        len(
            re.findall(
                r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
                (d / f"{stem}status.log").read_text(),
                re.M,
            )
        )
        == count
    )
times = defaultdict(list)
for o, order in enumerate(["forward", "reverse"]):
    log = iter((d / f"{order}.log").read_text().splitlines())
    seq = libs[:: 1 - 2 * o]
    assert next(log) == "sweep width 524288 spacing 1024"
    assert "CU 72 wave 64 mode J rows 144 stride 524292" in next(log)
    for n in seq:
        line = next(log)
        assert line.startswith(f"ok ./{n}.so 144 294912 ") and line.endswith(
            "capacity 72 blocks 144"
        )
    for t in range(24):
        for a in range(2):
            for slot in range(3):
                j = 2 - slot if (t // 3) % 2 else slot
                n = seq[(t + [0, 1, 2][j]) % 3]
                tag, val = next(log).rsplit(" ", 1)
                assert tag == f"time ./{n}.so {t} {(a + t) % 2}" and float(val) > 0
                times[o, n, (a + t) % 2].append(float(val))
    for t in range(9):
        for n in seq:
            assert next(log).startswith(f"stage ./{n}.so {t} ")
    assert next(log, None) is None


def metric(v, n):
    return median(v[0, n, 0] + v[1, n, 0])


def diff(v, base, n):
    gains = [1 - median(v[o, n, 0]) / median(v[o, base, 0]) for o in range(2)]
    noise = max(
        abs(1 - median(v[o, k, 1]) / median(v[o, k, 0]))
        for o in range(2)
        for k in (base, n)
    )
    return f"{gains[0]:+.3%} / {gains[1]:+.3%} | {noise:.3%}"


def trace(n):
    a = d / "stamps"
    assert (a / f"{n}.exit").read_text() == "0\n"
    for row in (a / f"{n}.hash").read_text().splitlines():
        key, file = row.split()
        assert files[file] == key
    log = (a / f"{n}.log").read_text()
    assert not re.search(
        r"terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:",
        log,
        re.I,
    )
    rows = list(csv.DictReader((a / f"{n}.csv").open()))
    assert len(rows) == 78
    assert len({(r["queue-id"], r["gpu-id"], r["pid"]) for r in rows}) == 1
    for j, row in enumerate(rows):
        assert ("topk_repair_kernel" if j % 2 else "topk_ragged_kernel") in row[
            "KernelName"
        ]
        assert row["grd"] == "147456" and row["wgr"] == "1024"
        assert int(row["BeginNs"]) < int(row["EndNs"])
    return [
        median(
            (int(r["EndNs"]) - int(r["BeginNs"])) / 1000 for r in rows[12 + i : 60 : 2]
        )
        for i in (0, 1)
    ]


print("| 库 | 完整 μs | 选择 μs | 修复 μs | 相对 bq1 正 / 逆序节时 | A/A |")
print("|---|---:|---:|---:|---:|---:|")
for n in libs:
    s, r = trace(n)
    print(
        f"| [{n}](evidence/stamps/{n}.csv) | {metric(times, n):.2f} | {s:.2f} | {r:.2f} | {diff(times, 'bq1', n)} |"
    )
log = iter((d / "validate.log").read_text().splitlines())
assert "pci_bus_id=192," in next(log)
for n in libs[1:]:
    assert next(log) == n + " " + files[n + ".so"]
print(
    "\n| 第 0 行高分位置 | bq1 / bq4 列表行 | bq1 μs | bq4 μs | 相对 bq1 正 / 逆序节时 | A/A |"
)
print("|---|---:|---:|---:|---:|---:|")
for shift in range(3):
    tms = defaultdict(list)
    counts = []
    for n in libs[1:]:
        miss = shift == 1 or (shift == 0 and n == "bq1")
        meta = [-2, 4454399, 0, 0] if miss else [-2, -1606158847, 1082130431, 508]
        counts.append(144 - int(miss))
        assert (
            next(log)
            == f"check {shift} {n} {counts[-1]} {[0] if miss else []} 294912 {meta}"
        )
    for o in range(2):
        for t in range(16):
            for a in range(2):
                for n in libs[1:][:: 1 - 2 * o]:
                    tag, val = next(log).rsplit(" ", 1)
                    assert (
                        tag == f"time {shift} {o} {t} {(t + a) % 2} {n}"
                        and float(val) > 0
                    )
                    tms[o, n, (t + a) % 2].append(float(val))
    print(
        f"| {196608 + shift} | {counts[0]} / {counts[1]} | {metric(tms, 'bq1'):.2f} | {metric(tms, 'bq4'):.2f} | {diff(tms, 'bq1', 'bq4')} |"
    )
assert next(log, None) is None
