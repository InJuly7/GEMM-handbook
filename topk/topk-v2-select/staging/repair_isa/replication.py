"""Report within-run contrasts. Keep independent orders and A/A judgments."""

import csv
from pathlib import Path

roots = ["wave", "gate4", "four"]


def rows(n):
    with (Path("..") / n / "comparisons.csv").open() as f:
        return {
            r["case"]: r
            for r in csv.DictReader(f)
            if r["from"] == "cc3" and r["to"] == "g26"
        }


tests = [rows(n) for n in roots]
common = [m for m in tests[0] if all(m in t for t in tests)]
print("| 输入 | 第 52 轮 | 第 53 轮 | 第 54 轮 |")
print("|---|---:|---:|---:|")
for m in common:
    print(
        "| "
        + m
        + " | "
        + " | ".join(
            f"[{t[m]['mean']} {t[m]['result']}](../{n}/data/standard/forward-{m}.log)"
            if m.isupper()
            else f"[{t[m]['mean']} {t[m]['result']}](../{n}/data/mixed/forward-{m}.log)"
            for t, n in zip(tests, roots)
        )
        + " |"
    )
