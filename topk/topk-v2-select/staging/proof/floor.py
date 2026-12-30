"""Make the first equal sample pair score less than the discarded plateau."""

import numpy as np
from pathlib import Path

counts = [1536, 2046, 2047, 2048, 3072]


def cases(gap):
    rows = []
    for r in range(192):
        n = 65536 - r
        row = np.full(n, -1 + 512 * 2**-24, np.float32)
        row[:8192] = -1
        pos = np.random.default_rng(15091 + r).permutation(8192)[:gap]
        row[pos] = -1 + (4095 - np.arange(gap) % 2048) * 2**-24
        row[-1] = np.inf
        rows.append(row)
    return rows


if __name__ == "__main__":
    # Use the same six-library timing and validation code as the risk batches.
    body = Path(__file__).with_name("risk.py").read_text()
    code = (
        body[: body.index("source = []")]
        + """for gap in counts:
    setting=(8192,gap,"floor")
    rows=cases(gap)
"""
        + body[body.index("    fixture = ck.fixture") :]
    )
    exec(compile(code, "floor_timer.py", "exec"))
