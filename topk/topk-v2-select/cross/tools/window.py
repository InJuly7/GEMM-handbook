"""Probe short-register aggregation and the compressed 3xfloat4 rank window."""

import sys
from pathlib import Path
import numpy as np
import check_outputs as check


def cases():
    rng = np.random.default_rng(20261230)
    for n in [4095, 4096, 8186, 8189, 8192, 8193, 16377, 16383, 16384, 16385]:
        for mid in (-1.0, -0.0, np.nan, np.inf):
            x = rng.standard_normal(n, dtype=np.float32)
            x[n // 2 - 32 : n // 2 + 32] = mid
            yield x
            x = np.full(n, mid, dtype=np.float32)
            x[n // 2] = 7
            x[:64] = -np.inf
            yield x
        for winners in [2047, 2048, 2049]:
            x = np.full(n, -1, dtype=np.float32)
            x[:winners] = 1
            yield rng.permutation(x)
            x = x[::-1].copy()
            x[n // 2 - 2 : n // 2 + 2] = np.nan
            yield x
    for top, step, plateau in [
        (-1 + 2**-12, 2**-24, -1.0),
        (1 + 15.5 / 1024 - 2**-23, 2**-23, 1.0),
    ]:
        for size in (4093, 4096, 8191, 8194, 12279, 12283, 12286, 12287, 12288, 12289):
            for inside in (2046, 2047, 2048, 2049, 3500):
                # Mostly repeated high keys. The last +inf consumes one rank.
                x = np.full(65536, plateau, np.float32)
                x[:size] = top - step * 2850
                x[:inside] = top - step * rng.choice([0, 1, 2046, 2047], size=inside)
                x[-1] = np.inf
                yield x
                y = x.copy()
                rng.shuffle(y[:size])
                y[size - 1] = top - step * 2048
                yield y
            for j in (0, 1, 2047, 2048):
                x = np.full(65536, plateau, np.float32)
                x[:size] = top - step * rng.integers(0, 4095, size=size)
                x[j] = np.nan
                x[-2:] = np.inf
                yield x


if __name__ == "__main__":
    check.rows = cases
    check.main([Path(p) for p in sys.argv[1:]])
