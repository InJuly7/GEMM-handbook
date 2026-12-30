"""Run from sparse/ with python3 -B phase/pair_report.py [archive]."""

from pathlib import Path
import sys
from collections import defaultdict

sys.path.insert(0, "tools")
from paired import hashes, idle, metric, diff

d = Path("phase/data")
libs = ["bt0", "bt2"]
assert (d / "exit.log").read_text() == "OK\n"
files = hashes([d / "build.sha"], [".", ".."])
idle(d / "status.log", 1)
log = iter((d / "pairs.log").read_text().splitlines())
assert "pci_bus_id=192," in next(log)
for n in libs:
    assert next(log) == n + " " + files[n + ".so"]
print(
    "| 输入 | 第 0 行可用对数 | 列表行 bt0 / bt2 | bt0 → bt2 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |"
)
print("|---|---:|---:|---:|---:|---:|---:|---|")
regular = [2, 4, 6, 10, 12, 14, 18, 20, 22, 26, 28, 30]
for case, pairs in [
    ("double", [k for k in regular if k != 10]),
    ("last", [30]),
    ("none", []),
    (0, regular),
    (1, regular),
]:
    assert next(log) == f"pairs {case} {pairs}"
    assert next(log).startswith(f"phase {case} ")
    rows = []
    for n in libs:
        missed = (
            [0] if case == "none" or (case in ("double", "last") and n == "bt0") else []
        )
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
        f"| {case} | {len(pairs)} | {rows[0]} / {rows[1]} | {metric(v, libs[0]):.2f} → {metric(v, libs[1]):.2f} | {diff(v, *libs)} |"
    )
assert next(log, None) is None
