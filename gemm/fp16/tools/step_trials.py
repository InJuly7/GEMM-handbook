"""Recompute the extra retained edges from both batches, not from displayed ratios."""
from decimal import Decimal
from hashlib import sha256
import json
from statistics import median

from check import ADMISSION, CASES, TAGS
from lineage import BASE, MAINLINE, ROUTE_BASE

STEP_DIR = BASE / "experiments/report/steps"
SIGNATURE = "5fd502a7ecfa8795dd8615b1e1273b818922c0e934ae9d31203e6f3a328400ff"
IDS = {
    "p08_pad_b": "pad", "async_a": "a", "matrix_b_async_a": "la", "p12_async_a": "dual",
    "m03_unroll": "unroll", "wgmma_wide": "grid", "m07_ss": "ss",
}
# The screen is run before the follow-up single changes. Never mix the batches.
BATCH = {"async_a": "screen", "matrix_b_async_a": "followup", "p12_async_a": "followup"}


def read_measurements(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SIGNATURE:
        raise ValueError(f"changed FP16 measurements: {path}")
    return json.loads(raw)


DATA = read_measurements(STEP_DIR / "measurements.json")


def evaluate(batch, a, b):
    rows = DATA[batch]
    if list(rows).index(a) >= list(rows).index(b):
        raise ValueError("not in forward order")
    cases = {}
    for case in CASES:
        def times(n, tag):
            return [Decimal(str(x)) * 1000 for x in rows[n]["samples"][tag][case]["ms"]]
        cases[case] = dict(
            rounds=[dict(parent_ok=True, child_ok=True, parent_us=times(a, t), child_us=times(b, t))
                    for t in TAGS[:2]],
            aa={n: [median(times(n, t)) for t in TAGS[2:]] for n in (a, b)})
    return ADMISSION["evaluate"](dict(parent=a, child=b, cases=cases), {"uniform"}, {"integer"})


def duration(batch, key):
    sample = DATA[batch][key]["samples"]
    return median(x * 1000 for t in TAGS[:2] for x in sample[t]["uniform"]["ms"])


class Step:
    def __init__(self, a, b):
        self.a, self.b = a, b
        if ROUTE_BASE[b.name] != a.name:
            raise ValueError("wrong step baseline")
        self.batch = BATCH[b.name]
        for cap in (a, b):
            key = IDS[cap.name]
            row = DATA[self.batch][key]
            fresh = DATA["confirm"][key]
            start = 6 if key in ("grid", "unroll", "ss") else 4
            body = b"\n".join(MAINLINE[cap.name].read_bytes().splitlines()[start:])
            if (sha256(body).hexdigest() != row["body"] or row["body"] != fresh["body"]
                    or row["sass"] != fresh["sass"] or row["sha256"] == fresh["sha256"]):
                raise ValueError(f"{key}: source, SASS or validation mismatch")
        x, y = IDS[a.name], IDS[b.name]
        self.results, decision = evaluate(self.batch, x, y)
        self.confirmation, independent = evaluate("confirm", x, y)
        if not all(text.startswith("主测提速") for text in (decision, independent)):
            raise ValueError(f"{x} -> {y} failed screening or confirmation")
        self.passed = self.confirmed = True
        self.g = float(self.results["uniform"][2])
        self.speed = 1 / (1 - self.g)
        self.fresh = {"G": f"{float(self.confirmation['uniform'][2]):+.5%}"}

    def evidence(self):
        x, y = IDS[self.a.name], IDS[self.b.name]
        lines = [f"### {self.a.src.stem} -> {self.b.src.stem}", "",
                 f"实测标识 `{x}` -> `{y}`. [采样范围和源码](../steps/README.md) / [原始批均值](../steps/measurements.json)", "",
                 "| 批次 | 输入 | 正序基线 / 候选 us | 逆序基线 / 候选 us | 正序 / 逆序节时 | G | N | 主测门槛 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        for batch, results in ((self.batch, self.results), ("confirm", self.confirmation)):
            for case in ("uniform", "integer"):
                times, (f, r), g, noise, _ = results[case]
                a, b, c, d = map(float, times)
                threshold = f"{float(ADMISSION['mainline_threshold'](noise)):.5%}" if case == "uniform" else "-"
                lines.append(f"| {batch} | {case} | {a:.3f} / {b:.3f} | {c:.3f} / {d:.3f} | "
                             f"{float(f):+.5%} / {float(r):+.5%} | {float(g):+.5%} | {float(noise):.5%} | {threshold} |")
        return lines + [""]
