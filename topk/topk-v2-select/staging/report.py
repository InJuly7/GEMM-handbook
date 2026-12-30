"""Run from staging/, accepting an optional binary archive directory."""

import csv
import sys
import re
from pathlib import Path

sys.path.insert(0, "../sparse/tools")
from paired import hashes, idle, trace, time_data, metric, diff

d = Path("evidence")
files = hashes([d / "build.sha"], [".", "../cross", "../sparse", ".."])
libs = ["bn4", "bs3", "bn1", "bs1", "bs2"]
idle(d / "status.log", 13)
for name, size, tail in [
    ("window", 1720320, "75 75 280 280"),
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    header, count, *lines = (d / f"{name}.log").read_text().splitlines()
    assert "pci_bus_id=192," in header and count.endswith(str(size))
    assert lines == [f"{n}.so {files[n + '.so']} ok {tail}" for n in libs]
print("| 输入 | 比较 | 完整 μs | 正序 / 逆序节时 | 平均 | A/A | 结论 |")
print("|---|---|---:|---:|---:|---:|---|")
for m in "CHFJL":
    times = time_data(d, m, libs, 21, [f"CU 72 wave 64 mode {m} rows"])
    pairs = [("bn4", "bs3"), ("bn4", "bs1")]
    if m in "CH":
        pairs += [("bn1", "bs1"), ("bn1", "bs2"), ("bs1", "bs2"), ("bs2", "bs3")]
    for x, y in pairs:
        print(
            f"| [{m}](evidence/forward-{m}.log) | [{x} → {y}](evidence/reverse-{m}.log) | {metric(times, x):.2f} → {metric(times, y):.2f} | {diff(times, x, y)} |"
        )
assert (d / "exit.log").read_text() == "OK\n"
counter = Path("counters")
assert (counter / "exit.log").read_text() == "OK\n"
hashes([counter / "pmc.sha"], ["."])
idle(counter / "status.log", 6)
print(
    "\n| 输入 | 库 | 选择 μs | 修复 μs | VMEM 读 | VMEM 写 | VALU | LDS | LDS bank 冲突 |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for m in "CH":
    path = d / "stamps" / m
    idle(path / "status.log", 5)
    passes = []
    for mode in ("pmc", "pmc-read", "pmc-write"):
        p = counter / f"{mode}-{m}"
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
        passes.append(rows[1::2])
    for j, n in enumerate(libs):
        s, r = trace(path, n, files, f"mode {m} rows 856")
        row = passes[0][j]
        assert all(
            rec[j]["SQ_INSTS_VMEM_WR"] == row["SQ_INSTS_VMEM_WR"] for rec in passes
        )
        assert int(row["SQ_INSTS_VMEM_WR"]) == (109650 if n.startswith("bn") else 27200)
        vals = " | ".join(
            row["SQ_" + k]
            for k in (
                "INSTS_VMEM_RD",
                "INSTS_VMEM_WR",
                "INSTS_VALU",
                "INSTS_LDS",
                "LDS_BANK_CONFLICT",
            )
        )
        print(
            f"| [{m}](counters/pmc-{m}/metrics.csv) | [{n}](evidence/stamps/{m}/{n}.csv) | {s:.2f} | {r:.2f} | {vals} |"
        )
