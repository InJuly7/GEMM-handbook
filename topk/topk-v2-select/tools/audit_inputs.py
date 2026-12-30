"""Exercise missed hot bins, adjacent sample ties and speculative counts on both sides of K."""

import numpy as np
import check_outputs as verify
import sys
from pathlib import Path


def inputs():
    rng = np.random.default_rng(236)
    for length in (16385, 32767, 65536, 131075):
        for count in (0, 1, 2047, 2048, 2049, 2050, 4096):
            for higher in (0, 1, 2):
                x = np.full(length, -2, np.float32)
                x[:count] = 1
                if higher:
                    x[-higher:] = 3
                yield x.copy()
                yield rng.permutation(x)
                if count == 2048:
                    x[0:count:2] = 2.0
                    yield x.copy()
            # Many winners on one thread force quota saturation.
            x = np.full(length, -1, np.float32)
            x[:count] = 1
            x[::4096] = 3
            yield x
        for v in (np.inf, -np.inf, np.nan, 0.0, -0.0, 1e-8, -1e-8, 65536.0):
            x = rng.standard_normal(length, dtype=np.float32)
            x[length // 2 : length // 2 + 2] = v
            yield x
            y = x.copy()
            y[:: length // 4] = v
            yield y
    for n in (4096, 8191, 8194, 16382, 32768):
        for threshold in (0.0, -0.0, np.nan, np.inf, -np.inf):
            x = np.full(n, threshold, dtype=np.float32)
            x[1::4] = rng.standard_normal(len(x[1::4]), dtype=np.float32)
            yield x


if __name__ == "__main__":
    verify.rows = inputs
    verify.main([Path(s) for s in sys.argv[1:]])
