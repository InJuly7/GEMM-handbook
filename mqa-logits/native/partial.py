"""Retain interrupted runs as single-order diagnostics. Never combine separate captures."""

from pathlib import Path
import importlib.util
from statistics import median, quantiles
import sys

spec = importlib.util.spec_from_file_location(
    "native_audit", Path(__file__).with_name("analyze.py")
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
root = Path(sys.argv[1])
a.verify(root)
rows = []
for file in sorted((root / "raw").glob("*-*-*.log")):
    order, L, z = file.stem.split("-")
    if order not in a.orders:
        continue
    L, z = int(L), int(z)
    log = file.read_text()
    assert f"prefix_tokens={L * 64 - 576 if z else 0} " in log
    check = [
        dict(x.split("=") for x in line.split()[1:])
        for line in log.splitlines()
        if line.startswith("CHECK ")
    ]
    assert [int(x["v"]) for x in check] == list(range(1, 11))
    raw = [line.split()[1:] for line in log.splitlines() if line.startswith("TIME ")]
    assert [tuple(map(int, line[:4])) for line in raw] == [
        (r, p ^ (r & 1), i, 32)
        for r in range(31)
        for p in (0, 1)
        for i in (a.ids if order == "forward" else a.ids[::-1])
    ]
    for i, c in enumerate(check, 1):
        assert c["errors"] == "0" and int(c["kept"]) == (
            15465 if z else 1920 * L - 1815
        )
        assert (int(c["grid"]), int(c["block"])) == a.geometry(i, L)[:2]
        if i == 1:
            continue
        x, y = (
            [float(line[-1]) for line in raw if int(line[2]) == i and int(line[1]) == p]
            for p in (0, 1)
        )
        assert all(0 < t < float("inf") for t in x + y)
        q = quantiles(x, n=10, method="inclusive")
        rows.append(
            dict(
                pages=L,
                mode=z,
                order=order,
                name=a.names[i],
                us=median(x),
                copy=median(y),
                aa=abs(median(y) / median(x) - 1) * 100,
                p10=q[0],
                p90=q[8],
                **c,
            )
        )
a.write_csv(root / "by_order.csv", rows)
print(len(rows), "single-order summaries")

# The second S6 capture contains all hipprof passes and only six rocprof groups.
repeat = root.with_name(root.name + "-clean")
assert (root / "raw/env.log").read_bytes() == (repeat / "raw/env.log").read_bytes()
summary = []
passes = []
for L in (1769, 256):
    for z in (0, 1):
        groups = tuple(a.TCC)
        if L == 1769:
            groups += ("math",) if z else a.GROUPS
        r, x = a.pmcs(repeat, L, z, {int(d["v"]): d for d in rows}, groups)
        passes.extend(r)
        summary.extend(x.values())
a.write_csv(repeat / "passes.csv", passes)
a.write_csv(repeat / "pmc.csv", summary)
print(len(passes), "S6 launch records checked")
