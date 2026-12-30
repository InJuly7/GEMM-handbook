"""Exercise selection near the length cutoff and reuse the standard fixture on offsets 0..7."""

import numpy as np
import sys
from pathlib import Path
import check_outputs as check


def rows():
    for n in [262140, 262141, 262142, 262143, 262144, 262145, 262146, 262147]:
        for k in range(8):
            x = np.full(n, -1, np.float32)
            if k in (0, 1, 2):
                x[:8192] = np.float32(-1) + ((np.arange(8192) * 37) % 3073).astype(
                    np.float32
                ) * np.float32(2**-24)
                x[-1 - k] = np.inf
            elif k == 3:
                x[n // 2 : n // 2 + 2] = -70000
            elif k == 4:
                x[np.arange(2048) * (n - 1) // 2047] = 1
            elif k == 5:
                x[::16] = np.float32(-1 + 2**-24)
            elif k == 6:
                x[::4096] = -np.inf
                x[1::4096] = np.nan
                x[-1] = np.inf
            else:
                x[:2048] = 1
            yield x


if __name__ == "__main__":
    # One short sentinel keeps both fixture groups nonempty.
    check.rows = lambda: [*rows(), np.ones(2049, dtype=np.float32)]
    check.main([Path(s) for s in sys.argv[1:]])
