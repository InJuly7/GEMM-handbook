"""Stress byte boundaries, partial vectors, index offsets and tie sort sizes."""

from pathlib import Path
import sys
import check_outputs as verify
import numpy as np


def cases():
    rng = np.random.default_rng(20261229)
    for n in (
        2049,
        2050,
        2051,
        4095,
        4096,
        4097,
        8188,
        8189,
        8190,
        8191,
        8192,
        8193,
        12289,
        16380,
        16381,
        16382,
        16383,
        16384,
        16385,
    ):
        for count in (1, 2, 32, 33, 64, 65, 128, 129, 1024, 1025, 2048, 2049):
            for remain in sorted({1, min(count, 2048), min(count // 2 + 1, 2048)}):
                above = 2048 - remain
                if above + count > n:
                    continue
                x = np.full(n, -np.inf, dtype=np.float32)
                x[:above] = np.inf
                x[above : above + count] = np.resize(
                    np.array([-0.0, 0.0, 1.0e-9], np.float32), count
                )
                yield rng.permutation(x)
        for v in (-1.0, 1.0, -1.0e-7, -65504.0, 65504.0, -np.inf, np.nan):
            x = np.full(n, v, dtype=np.float32)
            x[::2] = np.float32(1.0e6)
            x[1::4] = np.float32(-1.0e6)
            yield x
        x = rng.standard_normal(n, dtype=np.float32)
        x[-3:] = np.inf
        yield x
        x = np.full(n, -10.0, dtype=np.float32)
        x[-2048:] = 1.0
        yield x
    # check_outputs expects a second group of longer rows.
    yield rng.standard_normal(16407, dtype=np.float32)


if __name__ == "__main__":
    verify.rows = cases
    verify.main([Path(s) for s in sys.argv[1:]])
