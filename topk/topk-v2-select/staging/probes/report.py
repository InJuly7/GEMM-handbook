"""Read only checked host, timestamp and independent coverage evidence."""

from hashlib import sha256
import csv
import sys
import re
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, "../../sparse/tools")
from paired import hashes, idle, metric, time_data, diff, trace

adaptive = Path.cwd().name == "adaptive"
refine = Path.cwd().name in ("refine", "adaptive")
focus = "g08" if refine else "g04"
libs = (
    ["bs3", "g07", "g08", "g09", "g10", "g11"]
    if refine
    else ["bs3", "g03", "g04", "g05", "g06", "g07"]
)
if adaptive:
    sys.path.insert(0, str(Path.cwd()))
    import model

    model.bounds()
    libs = list(model.versions)
    focus = "g13"
d = Path("bal")
assert (d / "exit.log").read_text() == "OK\n"
files = hashes([d / "build.sha"], [d, "..", "../../cross", "../.."])
idle(d / "status.log", 7 if refine else 11)
for name, size, tail in [
    ("window", 1720320, "75 75 280 280"),
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    header, count, *lines = (d / f"{name}.log").read_text().splitlines()
    assert "pci_bus_id=192," in header and count.endswith(str(size))
    assert lines == [f"{n}.so {files[n + '.so']} ok {tail}" for n in libs]
for pad in range(4):
    for length in range(4096, 12289 - pad):
        for groups in (16, 64):
            first = length // (groups * 2)
            last = (2 * groups - 1) * length // (groups * 2)
            assert ((first + pad) & ~3) - pad >= 0
            assert ((last + pad) & ~3) - pad + 256 // groups <= length
print("| 输入 | 版本 | bs3 → 版本 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |")
print("|---|---|---:|---:|---:|---:|---|")
for m in "CH" if refine else "CHDJ":
    times = time_data(d, m, libs, 24, [f"CU 72 wave 64 mode {m} rows 856"], True)
    for y in libs[1:]:
        print(
            f"| [{m}](bal/forward-{m}.log) | [{y}](bal/reverse-{m}.log) | {metric(times, 'bs3'):.2f} → {metric(times, y):.2f} | {diff(times, 'bs3', y)} |"
        )

    for y in libs[2:] if refine else ["g04", "g05"]:
        x = (
            "g13"
            if y == "g14"
            else "g07"
            if refine
            else {"g04": "g03", "g05": "g04"}[y]
        )
        print(
            f"| {m} | {x} → {y} | {metric(times, x):.2f} → {metric(times, y):.2f} | {diff(times, x, y)} |"
        )


def raw(folder):
    path = Path(folder)
    assert (path / "exit.log").read_text() == "OK\n"
    hashes(
        [path / "files.sha"], [path, ".", "..", "../../cross", "../../sparse", "../.."]
    )
    idle(path / "status.log", 4 if folder == "more" else 1)
    log = iter((path / "measure.log").read_text().splitlines())
    assert "pci_bus_id=192," in next(log)
    for n in libs:
        assert next(log) == n + " " + files[n + ".so"]
    return log


def next_row(log, case, k):
    v = defaultdict(list)
    for o in range(2):
        for t in range(13):
            for a in range(2):
                for n in libs[:: 1 - 2 * o]:
                    stamp, val = next(log).rsplit(" ", 1)
                    assert (
                        stamp == f"time {case} {k} {o} {t} {(a + t) % 2} {n}"
                        and float(val) > 0
                    )
                    v[o, n, (a + t) % 2].append(float(val))
    return v


def show(label, k, v, counts):
    us = " | ".join(f"{metric(v, n):.2f}" for n in libs)
    print(f"| {label} | {k} | {counts} | {us} | {diff(v, 'bs3', focus)} |")


def heading():
    print(
        "\n| 位置 | 上沿项数 | 通过行 | "
        + " | ".join(libs)
        + f" | bs3 → {focus} 正 / 逆 | 平均 | A/A | 结论 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")


log = raw("edge")
heading()
for tag, label, old, new in [
    ("old", "旧窗口尾", 432, 108),
    ("new", "新窗口头", 0, 324),
    ("both", "重叠部分", 432, 432),
    ("neither", "两个窗口外", 0, 0),
]:
    for k in (2046, 3072):
        assert next(log) == f"checked {tag} {k} {old} {new} 884736"
        show(label, k, next_row(log, tag, k), new)
assert next(log, None) is None

log = raw("more")
if adaptive:
    result = []
    stats = []
    for tag, desc in [("single", "独立行"), ("mix", "交错"), ("holdout", "换种子")]:
        for k in model.sizes if tag == "single" else range(4):
            usable, extra, errors = model.metrics(tag, k)
            assert next(log).split() == [
                "checked",
                tag,
                str(k),
                str(usable),
                str(extra),
                "884736",
                *(f"{a}/{b}" for a, b in errors),
            ]
            v = next_row(log, tag, k)
            label = desc + str(k if tag == "single" else k + 1)
            result.append((label, v))
            stats.append((label, usable, extra, errors))
    assert next(log, None) is None
    print("\n| 输入 | 可用行 | 补采行 | " + " | ".join(libs) + " |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, usable, extra, errors in stats:
        print(
            f"| {label} | {usable} | {extra} | "
            + " | ".join(f"{a}/{b}" for a, b in errors)
            + " |"
        )
    print(
        "\n| 输入 | " + " | ".join(libs) + " | g07 → g13 正 / 逆 | 平均 | A/A | 结论 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, v in result:
        print(
            f"| {label} | "
            + " | ".join(f"{metric(v, n):.2f}" for n in libs)
            + " | "
            + diff(v, "g07", "g13")
            + " |"
        )
    with Path("comparisons.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "case",
                "reference",
                "test",
                "reference_us",
                "test_us",
                "forward",
                "reverse",
                "average",
                "noise",
                "result",
            ]
        )
        for label, v in result:
            for x in libs:
                for y in libs:
                    if x == y:
                        continue
                    gains, mean, aa, verdict = diff(v, x, y).split(" | ")
                    w.writerow(
                        [
                            label,
                            x,
                            y,
                            metric(v, x),
                            metric(v, y),
                            *gains.split(" / "),
                            mean,
                            aa,
                            verdict,
                        ]
                    )
else:
    heading()
    for tag, label in [
        ("start", "前段"),
        ("end", "后段"),
        ("random", "随机"),
        ("second", "次高单键"),
    ]:
        for k in (1024, 1536, 2046, 2047, 3072) if refine else (2046, 2047, 3072):
            status = next(log).split()
            assert (
                status[:3] == ["checked", tag, str(k)]
                and status[-1] == "884736"
                and len(status) == 7 + int(refine)
            )
            assert all(int(x) in range(0, 433, 108) for x in status[3:-1])
            show(label, k, next_row(log, tag, k), "/".join(status[3:-1]))
    assert next(log, None) is None
a = Path("more")
idle(a / "C/status.log", 6)
files["bench"] = next(
    x.split()[0]
    for x in Path("../evidence/build.sha").read_text().splitlines()
    if x.endswith("  bench")
)
if len(sys.argv) > 1:
    assert (
        sha256((Path(sys.argv[1]) / "bench-ak2").read_bytes()).hexdigest()
        == files["bench"]
    )
for pmc in ("pmc-read", "pmc-write", "pmc"):
    p = a / f"{pmc}-C"
    lines = (p / "run.log").read_text()
    assert "HIP_PROF:finish" in lines and not re.search(
        "terminated by signal|segmentation fault|error:", lines, re.I
    )
    assert re.findall(r"^ok ./([a-z0-9]+)\.so 850 1753088", lines, re.M) == libs
    rows = list(csv.DictReader((p / "metrics.csv").open()))
    assert len(rows) == 2 * len(libs)
    for idx, row in enumerate(rows):
        assert ("topk_repair_kernel" if idx % 2 else "topk_ragged_kernel") in row[
            "KernelName"
        ]
print("\n| 库 | 选择 μs | 修复 μs | VMEM 读 | VMEM 写 | LDS | VALU | 每线程私有字节 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for j, n in enumerate(libs):
    s, r = trace(a / "C", n, files, "mode C rows 856")
    line = (d / "forward-C.log").read_text().splitlines()[1 + j]
    assert line.startswith(f"ok ./{n}.so ")
    private = line.split(" resource ")[2].split()[2]
    vals = " | ".join(
        rows[2 * j + 1]["SQ_INSTS_" + k] for k in ("VMEM_RD", "VMEM_WR", "LDS", "VALU")
    )
    print(f"| [{n}](more/C/{n}.csv) | {s:.2f} | {r:.2f} | {vals} | {private} |")

if refine and not adaptive:
    log = raw("mixed")
    heading()
    for k in (1024, 1536, 1792, 2046, 2047, 2176, 2304, 2560, 3072):
        status = next(log).split()
        assert (
            status[:3] == ["checked", "mixed", str(k)]
            and len(status) == 8
            and status[-1] == "884736"
        )
        assert all(0 <= int(t) <= 432 for t in status[3:-1])
        assert int(status[5]) <= int(status[6]) <= int(status[4])
        show("逐行随机", k, next_row(log, "mixed", k), "/".join(status[3:-1]))
    assert next(log, None) is None
