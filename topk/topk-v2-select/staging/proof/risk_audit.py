"""Validate residual input generation, decoded rows and the six-way event sequence."""

from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from statistics import median
import ast
from floor import cases, counts
import numpy as np
import csv
import json
import sys

sys.path.insert(0, "../../sparse/tools")
from paired import idle, diff, metric

p = Path("data")
suite = sys.argv[1] if len(sys.argv) > 1 else "risk"
assert suite in ("risk", "floor")
idle(p / f"{suite}.status", 1)
assert (p / f"{suite}.log").read_text() == "OK\n"
for line in (p / f"{suite}.sha").read_text().splitlines():
    key, n = line.split()
    assert sha256((Path("../..") / n).read_bytes()).hexdigest() == key
files = {
    n: key
    for key, n in (line.split() for line in (p / "build.sha").read_text().splitlines())
}
log = [json.loads(line) for line in (p / f"{suite}.jsonl").read_text().splitlines()]
assert (
    len(log) == (7 if suite == "risk" else len(counts) + 1)
    and "pci_bus_id=192," in log[0]["device"]
)
names = "cq1 cu0 cv0 cv1 cv3 cv4".split()
assert log[0]["libs"] == {n: files[n + ".so"] for n in names}
fn = next(
    n
    for n in ast.parse(Path("risk.py").read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name == "inputs"
)
ns = {"np": np}
exec(compile(ast.Module([fn], type_ignores=[]), "risk.py", "exec"), ns)
inputs = ns["inputs"]
source = []
prior = [
    json.loads(line)
    for line in Path("../finish/data/risk.jsonl").read_text().splitlines()[1:]
]
print("\n| 场景 | " + " | ".join(names) + " | cu0→cv4 正 / 逆 | 平均 | A/A | 判定 |")
print("|---|" + "---:|" * 9 + "---|")
with open(suite + "s.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "scenario",
            "lib",
            "solved",
            "total",
            "selection",
            "repair",
            "vs_cu0",
            "vs_cq1",
        ]
    )
    for item, (kind, gap) in zip(
        log[1:],
        [
            ("dense", 1023),
            ("dense", 1536),
            ("dense", 2048),
            ("decoy", 0),
            ("ties", 0),
            ("mixed", 0),
        ]
        if suite == "risk"
        else [("floor", k) for k in counts],
    ):
        assert item["setting"] == [8192, gap, kind] and item["checked"]
        ns["setting"] = item["setting"]
        if kind == "floor":
            rows = cases(gap)
        elif kind == "mixed":
            rows = [source[i % 5][i] for i in range(192)]
        else:
            rows = list(inputs(192))
            source.append(rows)
        assert item["hash"] == sha256(b"".join(x.tobytes() for x in rows)).hexdigest()
        if suite == "risk":
            assert (
                item["hash"] == prior[len(source) - 1 if kind != "mixed" else 5]["hash"]
            )
            assert (
                item["solved"]["cu0"]
                == prior[len(source) - 1 if kind != "mixed" else 5]["solved"]["cu0"]
            )
        v = defaultdict(list)
        events = iter(item["samples"])
        for o, seq in enumerate([names, names[::-1]]):
            for t in range(24):
                for arm in range(2):
                    for j in [0, 1, 5, 2, 4, 3][:: 1 if t % 12 < 6 else -1]:
                        n = seq[(j + t) % 6]
                        a, b, c, d, x = next(events)
                        assert (a, b, c, d) == (o, t, (t + arm) % 2, n) and x > 0
                        v[o, n, c].append(x)
        assert next(events, None) is None
        assert [x[0] for x in item["stages"]] == names * 9
        title = kind + str(gap) if gap else kind
        for n in names:
            ids = item["solved"][n]
            assert sorted(set(ids)) == ids and all(0 <= i < 192 for i in ids)
            if n == "cq1":
                assert not ids
            ts = [x[1:] for x in item["stages"] if x[0] == n]
            w.writerow(
                [
                    title,
                    n,
                    len(ids),
                    metric(v, n),
                    *map(median, zip(*ts)),
                    diff(v, "cu0", n),
                    diff(v, "cq1", n),
                ]
            )
        print(
            f"| {title} | "
            + " | ".join(f"{metric(v, n):.2f}" for n in names)
            + " | "
            + diff(v, "cu0", "cv4")
            + " |"
        )
