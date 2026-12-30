"""Enumerate every rotation of C's 8192-score prefix with the same multiset."""

import numpy as np
import csv
from collections import Counter
from pathlib import Path

w = 8192
u = (np.arange(w) * 37) % 3073
hit = (u >= 2049).astype(int)
assert hit.sum() >= 2047 and not np.any((u == 0) & (np.roll(u, 1) == 0))
# One additional -1 at the end of the prefix cannot change the aligned split.
split = ((w + 3 + 3) & ~3) - 3
assert split == ((w - 1 + 3 + 3) & ~3) - 3 == 8193
lengths = Counter()
for r in range(850):
    n = 131072 - r
    skip = ((n - 1 + 3) & ~3) - (split + 3)
    lengths[n - skip] += 1
rot = np.arange(w)
acc = np.cumsum(np.r_[0, hit, hit])
print(
    "| 窗口数 | 相位 0 命中范围 | 全相位命中范围 | 门槛分子 | 相位 0 通过行 | 全相位通过行范围 | 存在漏判的相位数 |"
)
print("|---:|---:|---:|---:|---:|---:|---:|")
with Path("period.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["windows", "level", "rotation", "accepted"])
    for groups, levels in [(4, (128,)), (16, (128, 160, 256, 288)), (64, (288,))]:
        measured = []
        width = 256 // groups
        for length, count in sorted(lengths.items()):
            odd = 2 * np.arange(groups) + 1
            center = (
                odd * (length // 8) if groups == 4 else odd * length // (2 * groups)
            )
            base = ((center + 3) // 4) * 4 - 3
            assert min(base) >= 0 and max(base) + width <= w
            starts = (base[:, None] - rot) % w
            val = (acc[starts + width] - acc[starts]).sum(axis=0)
            for j in (0, 1, 305, 8191):
                assert sum(np.roll(hit, j)[i : i + width].sum() for i in base) == val[j]
            measured.append((length, count, val))
        for level in levels:
            ok = sum(
                count * (v * length >= level * 2047) for length, count, v in measured
            )
            x = np.array([v for _, _, v in measured])
            print(
                f"| {groups} | {x[:, 0].min()}–{x[:, 0].max()} | {x.min()}–{x.max()} | {level} | {ok[0]} | {ok.min()}–{ok.max()} | {(ok < 850).sum()} |"
            )
            for shift, num in enumerate(ok):
                writer.writerow([groups, level, shift, num])
