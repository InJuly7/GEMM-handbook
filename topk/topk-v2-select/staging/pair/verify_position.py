"""Replay 432-row permutations without changing a score, offset or reference."""

from pathlib import Path
import sys
from hashlib import sha256
import subprocess
import tempfile

sys.path.insert(0, "../../sparse/tools")
from paired import idle, time_data, diff, metric

p = Path("data/position")
assert (p / "exit.log").read_text() == "OK\n"
idle(p / "status.log", 9)
keys = {
    name: key
    for line in Path("data/build.sha").read_text().splitlines()
    for key, name in [line.split()]
}
with tempfile.TemporaryDirectory() as path:
    for script, args in [
        ("../order/inputs.py", []),
        ("inputs.py", []),
        ("position.py", [str(Path("data").resolve())]),
    ]:
        subprocess.run(
            [sys.executable, "-B", Path(script).resolve(), *args],
            cwd=path,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    assert (Path(path) / "pairs.csv").read_bytes() == Path(
        "data/pairs.csv"
    ).read_bytes()
    for line in (p / "position.sha").read_text().splitlines():
        key, name = line.split()
        if name.endswith(".bin"):
            assert (
                key
                == sha256(
                    (
                        Path(path) / ("input-q.bin" if name == "input-B.bin" else name)
                    ).read_bytes()
                ).hexdigest()
            )
        elif name.startswith("position."):
            assert key == sha256(Path(name).read_bytes()).hexdigest()
        else:
            assert key == keys["custom" if name == "bench" else name]
names = "g22 g23 g21 g20".split()
print(
    "| 原行 359 所在位置 | g22 | g23 | g21 | g20 | g22→g23 正 / 逆 | 均值 | A/A | 判定 |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for m, at in zip("qijk", [359, 0, 216, 431]):
    v = time_data(p, m, names, 32, [f"mode {m} rows 432 "], True)
    print(
        f"| [{at}]({p}/forward-{m}.log) | "
        + " | ".join(f"{metric(v, n):.2f}" for n in names)
        + " | "
        + diff(v, "g22", "g23")
        + " |"
    )
