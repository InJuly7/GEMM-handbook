from pathlib import Path
import sys
import csv
from hashlib import sha256

sys.path.insert(0, "../../sparse/tools")
from paired import idle, time_data, metric, diff

d = Path("data")
assert (d / "exit.log").read_text() == "OK\n"
for line in (d / "build.sha").read_text().splitlines():
    key, name = line.split()
    if name in ["sweep", "g37.so"]:
        if len(sys.argv) < 2:
            continue
        path = Path(sys.argv[1]) / name
    else:
        path = Path("..") / name
    assert sha256(path.read_bytes()).hexdigest() == key
assert (d / "phase.log").read_text().splitlines() == [
    f"verified phase 2 repeats 64 mode {m} count 0" for m in "PWPW"
]
names = "b856 b144 b432 b216 b360 b288".split()
print(
    "| 测量 | 输入 | 144 | 216 | 288 | 360 | 432 | 856 | 856→432 正 / 逆 | 平均 | A/A | 判定 |"
)
print("|---|---|" + "---:|" * 9 + "---|")
with open("comparisons.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["phase", "mode", "grid", "us", "forward", "reverse", "mean", "AA", "result"]
    )
    for phase, title, ms in [
        ("full", "完整", "PWCHDJ"),
        ("repair", "仅空修复", "PW"),
        ("retest", "换序", "WP"),
    ]:
        seq = "b360 b288 b432 b856 b216 b144".split() if phase == "retest" else names
        idle(d / phase / "status.log", 1 + 2 * len(ms))
        for m in ms:
            count = 0 if m in "PW" else 850 if m in "CH" else 856
            v = time_data(d / phase, m, seq, 24, [f"mode {m} rows 856 "], True)
            for order in ["forward", "reverse"]:
                for line in (
                    (d / phase / f"{order}-{m}.log").read_text().splitlines()[1:7]
                ):
                    n = Path(line.split()[1]).stem
                    assert line.endswith(
                        f".so {count} 1753088 resource 62 27392 0 2 resource 61 18572 0 2 capacity 72 blocks {n[1:]}"
                    )
            print(
                f"| {title} | [{m}]({d}/{phase}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.3f}" for n in sorted(names))
                + " | "
                + diff(v, "b856", "b432")
                + " |"
            )
            for n in sorted(names):
                if n == "b856":
                    continue
                a, g, noise, label = diff(v, "b856", n).split(" | ")
                w.writerow(
                    [phase, m, n[1:], metric(v, n), *a.split(" / "), g, noise, label]
                )
