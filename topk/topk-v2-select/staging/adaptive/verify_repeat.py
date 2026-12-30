"""Verify the balanced six-seed replication and retain all contrasts."""

from pathlib import Path
import sys
import csv
from collections import defaultdict, Counter
from statistics import median
from model import versions, sizes, ranks
import numpy as np

sys.path.insert(0, "../../sparse/tools")
from paired import hashes, idle, metric, diff

p = Path("repeat")
files = hashes(
    [Path("bal/build.sha"), p / "files.sha"], ["bal", ".", "..", "../../cross", "../.."]
)
assert (p / "exit.log").read_text() == "OK\n"
idle(p / "status.log", 1)
log = iter((p / "measure.log").read_text().splitlines())
assert "pci_bus_id=192," in next(log)
for n in versions:
    assert next(log) == n + " " + files[n + ".so"]
out = []
print(
    "| 排列 | 种子 | "
    + " | ".join(versions)
    + " | g07 → g12 正 / 逆 | 平均 | A/A | 结论 |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for mode in ("sequence", "permuted"):
    for k in range(6):
        seed = 325634 + 4096 * k
        pop = np.resize(sizes, 432)
        if mode == "permuted":
            np.random.default_rng(seed).shuffle(pop)
        usable = pop >= 2047
        a, b, c, d = [(rank < pop[:, None]).sum(1) for rank in ranks(seed)]
        zone = (b >= 32) & (b < 64)
        masks = [
            a >= 32,
            b >= 32,
            b >= 64,
            b >= 40,
            (b >= 64) | (zone & (c >= 208)),
            (b >= 64) | (zone & (d >= 208)),
        ]
        errors = [f"{(m & ~usable).sum()}/{(~m & usable).sum()}" for m in masks]
        assert next(log).split() == [
            "checked",
            mode,
            str(k),
            "240",
            str(zone.sum()),
            "884736",
            *errors,
        ]
        v = defaultdict(list)
        for o in range(2):
            names = versions[:: 1 - 2 * o]
            for t in range(24):
                for a in range(2):
                    for j in range(6):
                        n = names[
                            (t + (0, 1, 5, 2, 4, 3)[j if t % 12 < 6 else 5 - j]) % 6
                        ]
                        tag, val = next(log).rsplit(" ", 1)
                        assert (
                            tag == f"time {mode} {k} {o} {t} {(t + a) % 2} {n}"
                            and 0 < float(val) < 1e6
                        )
                        v[o, n, (t + a) % 2].append(float(val))
        label = "交错" if mode == "sequence" else "打乱"
        print(
            f"| {label} | {seed} | "
            + " | ".join(f"{metric(v, n):.2f}" for n in versions)
            + " | "
            + diff(v, "g07", "g12")
            + " |"
        )
        for x in versions:
            for y in versions:
                if x == y:
                    continue
                g, m, noise, verdict = diff(v, x, y).split(" | ")
                out.append([label, seed, x, y, *g.split(" / "), m, noise, verdict])
assert next(log, None) is None
with Path("repeat_stats.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "case",
            "seed",
            "reference",
            "test",
            "forward",
            "reverse",
            "average",
            "noise",
            "result",
        ]
    )
    w.writerows(out)
print("\n| 参考 | 候选 | 12 批节时中位 | 提速 | 持平 | 未稳定 | 回退 |")
print("|---|---|---:|---:|---:|---:|---:|")
for x in ("bs3", "g07", "g08"):
    for y in ("g12", "g13", "g14"):
        entries = [r for r in out if r[2:4] == [x, y]]
        c = Counter(row[-1] for row in entries)
        val = median(float(row[-3][:-1]) for row in entries)
        print(
            f"| {x} | {y} | {val:+.3f}% | "
            + " | ".join(str(c[k]) for k in ("提速", "持平", "未稳定", "回退"))
            + " |"
        )
