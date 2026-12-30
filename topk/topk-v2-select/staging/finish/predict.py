"""Recompute the four disjoint 64-point windows on the original compressed fixtures."""

import numpy as np
from pathlib import Path

names = "cq1 cn0 ct0 ct1 ct4 ct5 cu0 cu2 cu3".split()


def hits(m):
    upper = {"a": 8188, "b": 8192, "c": 12284}[m]
    result = []
    for r in range(432):
        pad = r % 4
        active = upper - pad
        length = active + (pad or 4)
        pos = np.random.default_rng(902314 + r).permutation(active)[:2047]
        marked = np.zeros(active, dtype=np.int32)
        marked[pos] = 1
        coverage = 0
        for j in range(4):
            begin = (((2 * j + 1) * (length // 8) + pad) & ~3) - pad
            assert 0 <= begin <= active - 64
            coverage += marked[begin : begin + 64].sum()
        result.append(length * coverage)
    return np.array(result)


def validate():
    lines = []
    for m in "xabcefg":
        counts = hits(m) if m in "abc" else None
        for n in names:
            coeff = {"ct4": 256, "ct5": 320, "cu2": 256, "cu3": 320}.get(n, 128)
            for shift, size in enumerate([432, 72, 73, 47]):
                solved = 0
                if n != "cq1":
                    if m == "x":
                        solved = (size + 1) // 2
                    elif m in "abc":
                        solved = int((counts[:size] >= coeff * 2047).sum())
                lines.append(
                    f"{m} {n} {8 if n.startswith(('cn', 'ct')) else 0} {shift} {size} {solved} {int(n.startswith('cu'))} ok"
                )
    logged = Path("data/decode.log").read_text().splitlines()
    assert len(lines) == len(logged)
    assert lines == logged, [(a, b) for a, b in zip(lines, logged) if a != b][:5]


if __name__ == "__main__":
    validate()
