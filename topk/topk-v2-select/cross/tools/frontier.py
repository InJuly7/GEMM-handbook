"""Probe prefix, rank and alignment boundaries against independent stable sorting."""

from pathlib import Path
import sys
import numpy as np

import check_outputs as check


def counterexample(pad=0):
    # Alignment 0. A compressed length of 4094 goes to repair_small.
    # The last pre-cut value is a unique maximum, not the K-th key.
    # Start 1 restores the final full vector. Every thread then has at least two higher items.
    row = np.full(32767 if pad else 32766, -1, np.float32)
    row[: 2800 - pad] = row[31472 - pad :] = np.float32(-1 + 2**-24)
    row[2799 - pad] = np.float32(-1 + 2**-23)
    return row


def cases():
    yield counterexample()
    yield counterexample(1)
    rng = np.random.default_rng(1230)
    k = check.K
    for n in (16381, 16385, 24581, 32767, 32768, 65537, 131071):
        for level in (
            np.float32(-1),
            np.float32(1),
            np.float32(0),
            np.float32(-np.inf),
            np.float32(1e-7),
        ):
            high = np.nextafter(level, np.float32(np.inf))
            low = (
                np.nextafter(level, np.float32(-np.inf))
                if level != -np.inf
                else np.float32(np.nan)
            )
            for count in (k - 1, k, k + 1):
                for arrangement in (0, 1, 2):
                    row = np.full(n, level, np.float32)
                    row[: k + 7] = low
                    if arrangement == 0:
                        row[:count] = high
                    elif arrangement == 1:
                        row[-count:] = high
                    else:
                        row[: count // 2] = high
                        row[-(count - count // 2) :] = high
                    yield row
            for idx in (0, 1, k - 1, k, k + 1, 4096):
                row = np.full(n, level, np.float32)
                row[0 : k + 1 : 2] = high
                row[idx] = low
                row[-1] = np.inf
                yield row
            for length in (k - 1, k, k + 1):
                row = np.full(n, level, np.float32)
                pool = np.r_[0 : n // 5, 4 * n // 5 : n]
                rng.shuffle(pool)
                row[pool[:length]] = high
                row[pool[length : length + 16]] = low
                yield row
        # Split at a vector boundary with left_skip from 0 through 3.
        for pad in range(4):
            for at in (k - 1, k, k + 1):
                row = np.full(n, -1, np.float32)
                row[:at] = 1
                row[at + pad : at + pad + 2] = -2
                row[n // 2 + pad] = np.nan
                yield row
        for a in (0, n // 2, n - 1):
            row = np.full(n, np.nan, np.float32)
            row[a] = np.inf
            yield row


if __name__ == "__main__":
    check.rows = cases
    check.main([Path(p) for p in sys.argv[1:]])
