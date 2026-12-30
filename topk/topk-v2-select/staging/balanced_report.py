"""Run in staging/ with an optional argument pointing at the balanced binaries."""

from pathlib import Path
from collections import defaultdict
import sys

sys.path.insert(0, "../sparse/tools")
from paired import hashes, idle, time_data, metric, diff

d = Path("bal")
files = hashes([d / "build.sha"], [".", d, "../cross", ".."])
assert (d / "exit.log").read_text() == "OK\n"
idle(d / "status.log", 9)
libs = ["bn4", "bs3", "bs1", "g01", "g02", "f01"]
for name, size, tail in [
    ("window", 1720320, "75 75 280 280"),
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    header, count, *lines = (d / f"{name}.log").read_text().splitlines()
    assert "pci_bus_id=192," in header and count.endswith(str(size))
    assert lines == [f"{n}.so {files[n + '.so']} ok {tail}" for n in ("g01", "g02")]
print("| 输入 | 比较 | 完整 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |")
print("|---|---|---:|---:|---:|---:|---|")
for m in "CHD":
    v = time_data(d, m, libs, 24, [f"CU 72 wave 64 mode {m} rows 856"], True)
    for x, y in [
        ("bn4", "bs3"),
        ("bn4", "bs1"),
        ("bn4", "g01"),
        ("bn4", "g02"),
        ("f01", "g02"),
        ("bs3", "g01"),
        ("bs3", "g02"),
    ]:
        print(
            f"| [{m}](bal/forward-{m}.log) | [{x} → {y}](bal/reverse-{m}.log) | {metric(v, x):.2f} → {metric(v, y):.2f} | {diff(v, x, y)} |"
        )

edge = Path("edge")
assert (edge / "exit.log").read_text() == "OK\n"
idle(edge / "status.log", 1)
hashes([edge / "files.sha"], [".", edge, "../cross", ".."])
log = iter((edge / "measure.log").read_text().splitlines())
assert "pci_bus_id=192," in next(log)
for n in libs:
    assert next(log) == n + " " + files[n + ".so"]
print(
    "\n| 第 32 个命中 | 上沿项数 | 原 / 对齐通过行 | bn4 | bs3 | bs1 | g01 | g02 | f01 | bs3 → g02 正序 / 逆序节时 | 平均 | A/A | 结论 |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for tag, label, old, new in [
    ("old", "旧窗口尾", 432, 108),
    ("new", "新窗口头", 0, 324),
    ("both", "重叠部分", 432, 432),
    ("neither", "两个窗口外", 0, 0),
]:
    for k in (2046, 3072):
        assert next(log) == f"checked {tag} {k} {old} {new} 884736"
        v = defaultdict(list)
        for o in range(2):
            for t in range(13):
                for a in range(2):
                    for n in libs[:: 1 - 2 * o]:
                        stamp, val = next(log).rsplit(" ", 1)
                        assert (
                            stamp == f"time {tag} {k} {o} {t} {(a + t) % 2} {n}"
                            and float(val) > 0
                        )
                        v[o, n, (a + t) % 2].append(float(val))
        us = " | ".join(f"{metric(v, n):.2f}" for n in libs)
        print(f"| {label} | {k} | {old} / {new} | {us} | {diff(v, 'bs3', 'g02')} |")
assert next(log, None) is None
