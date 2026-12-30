"""Extract two independent Graph series and static assembly from the pre-existing runs."""

from pathlib import Path
import re
import json
import hashlib
import csv
import gzip
import sys
from statistics import median, quantiles
from collections import Counter

root = Path(sys.argv[1])
folder = Path("native/history")
folder.mkdir(exist_ok=True)
rows = []
digests = []


def read(p):
    digests.append(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(root))
    )
    return p.read_text()


for case, variants in [
    ("mqa-130", ["native3", "pipeline_auto"]),
    ("mqa-multistage", ["native2", "native3", "native6", "pipeline128"]),
]:
    d = json.loads(read(root / case / "results.json"))
    line = next(
        x
        for x in read(root / case / "interleave_remote.py").splitlines()
        if x.startswith("variants=")
    )
    print(case, line)
    for mode in ("random", "fake-prefix"):
        for name in variants:
            data = d[mode]["stats"][name]
            samples = data["samples_us"]
            assert (
                len(samples) == 50 and abs(data["median_us"] - median(samples)) < 1e-6
            )
            rows.append(
                dict(
                    source=case,
                    mode=mode,
                    name=name,
                    median=median(samples),
                    p10=quantiles(samples, n=10, method="inclusive")[0],
                    p90=quantiles(samples, n=10, method="inclusive")[8],
                    samples_us=json.dumps(samples),
                )
            )
with (folder / "graph.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
a = read(root / "mqa-six-versions/benchmark.s")
k = re.split(
    r"^_ZN9reference42paged_mqa_logits_grouped_native_fp8_kernel\w+:", a, flags=re.M
)[1].split(".Lfunc_end")[0]
counts = Counter(re.findall(r"^\t([a-z]\w+)", k, re.M))
assert counts["v_mmac_f32_16x16x32_fp8_fp8"] == 96
(folder / "native3.s.gz").write_bytes(gzip.compress(k.encode(), mtime=0))
(folder / "isa.json").write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n")
(folder / "sha256.txt").write_text("\n".join(digests) + "\n")
