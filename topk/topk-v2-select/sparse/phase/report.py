"""Run in sparse/ with python3 -B phase/report.py [archive]."""

from pathlib import Path
import sys
from collections import defaultdict

sys.path.insert(0, "tools")
from paired import hashes, idle, time_data, metric, diff, trace

d = Path("phase/result")
libs = ["bq4", "bt0"]
assert all((d / f"{p}exit.log").read_text() == "OK\n" for p in ("", "check-"))
files = hashes([d / "build.sha", d / "check.sha"], [".", d, ".."])
idle(d / "status.log", 6)
idle(d / "check-status.log", 1)
print(
    "| 相位 | bq4 → bt0 μs | 选择 μs | 修复 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |"
)
print("|---|---:|---:|---:|---:|---:|---:|---|")
for i in range(3):
    times = time_data(
        d,
        i,
        libs,
        20,
        [
            f"phase {i}",
            "sweep width 524288 spacing 1024",
            "CU 72 wave 64 mode J rows 144 stride 524292",
        ],
        True,
    )
    a = d / f"stamps-{i}"
    idle(a / "status.log", 2)
    s, r = zip(*(trace(a, n, files, f"phase {i}") for n in libs))
    print(
        f"| [{i}](result/forward-{i}.log) | {metric(times, libs[0]):.2f} → {metric(times, libs[1]):.2f} | {s[0]:.2f} → {s[1]:.2f} | {r[0]:.2f} → {r[1]:.2f} | {diff(times, *libs)} |"
    )
log = iter((d / "check.log").read_text().splitlines())
assert "pci_bus_id=192," in next(log)
for n in libs:
    assert next(log) == n + " " + files[n + ".so"]
print(
    "\n| 输入 | 列表行 bq4 / bt0 | bq4 → bt0 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |"
)
print("|---|---:|---:|---:|---:|---:|---|")
for case, miss in [
    (0, []),
    (1, [0]),
    (2, []),
    (1022, list(range(1, 9))),
    ("local", [0]),
    ("double", [0]),
]:
    assert next(log).startswith(f"phase {case} ")
    rows = []
    for n in libs:
        missed = miss if n == "bq4" or case == "double" else []
        rows.append(144 - len(missed))
        assert next(log).startswith(f"check {case} {n} {rows[-1]} {missed} 294912 ")
    v = defaultdict(list)
    for o in range(2):
        for t in range(16):
            for a in range(2):
                for n in libs[:: 1 - 2 * o]:
                    tag, val = next(log).rsplit(" ", 1)
                    assert (
                        tag == f"time {case} {o} {t} {(t + a) % 2} {n}"
                        and float(val) > 0
                    )
                    v[o, n, (a + t) % 2].append(float(val))
    print(
        f"| {case} | {rows[0]} / {rows[1]} | {metric(v, libs[0]):.2f} → {metric(v, libs[1]):.2f} | {diff(v, *libs)} |"
    )
assert next(log, None) is None
