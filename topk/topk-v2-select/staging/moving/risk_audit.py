"""Validate residual input generation, decoded rows and the ten-way event sequence."""

from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from statistics import median
import ast
import numpy as np
import csv
import json
import sys

sys.path.insert(0, "../../sparse/tools")
from paired import idle, diff, metric

p = Path("data")
idle(p / "risk.status", 1)
assert (p / "risk.log").read_text() == "OK\n"
for line in (p / "risk.sha").read_text().splitlines():
    key, n = line.split()
    assert sha256((Path("../..") / n).read_bytes()).hexdigest() == key
files = {
    n: key
    for key, n in (line.split() for line in (p / "build.sha").read_text().splitlines())
}
log = [json.loads(line) for line in (p / "risk.jsonl").read_text().splitlines()]
assert len(log) == 7 and "pci_bus_id=192," in log[0]["device"]
names = "cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5".split()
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
    for line in Path("../widened/data/risk.jsonl").read_text().splitlines()[1:]
]
print("\n| 场景 | " + " | ".join(names) + " | cv4→cx5 正 / 逆 | 平均 | A/A | 判定 |")
print("|---|" + "---:|" * 13 + "---|")
with open("risks.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "scenario",
            "lib",
            "solved",
            "total",
            "selection",
            "repair",
            "vs_cw4",
            "vs_cw5",
            "vs_cv4",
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
        ],
    ):
        assert item["setting"] == [8192, gap, kind] and item["checked"]
        ns["setting"] = item["setting"]
        if kind == "mixed":
            rows = [source[i % 5][i] for i in range(192)]
        else:
            rows = list(inputs(192))
            source.append(rows)
        assert item["hash"] == sha256(b"".join(x.tobytes() for x in rows)).hexdigest()
        baseline = prior[len(source) - 1 if kind != "mixed" else 5]
        assert item["hash"] == baseline["hash"]
        for n in ["cq1", "cw4", "cw5", "cv4"]:
            assert item["solved"][n] == baseline["solved"][n]
        v = defaultdict(list)
        events = iter(item["samples"])
        for o, seq in enumerate([names, names[::-1]]):
            for t in range(20):
                for arm in range(2):
                    for j in [0, 1, 9, 2, 8, 3, 7, 4, 6, 5][:: 1 if t < 10 else -1]:
                        n = seq[(j + t) % 10]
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
                    diff(v, "cw4", n),
                    diff(v, "cw5", n),
                    diff(v, "cv4", n),
                    diff(v, "cq1", n),
                ]
            )
        print(
            f"| {title} | "
            + " | ".join(f"{metric(v, n):.2f}" for n in names)
            + " | "
            + diff(v, "cv4", "cx5")
            + " |"
        )
