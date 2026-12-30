"""Keep the high scores and scatter only the bottom half of the window."""

from pathlib import Path
import numpy as np
from hashlib import sha256

for m, dest in zip("abef", "uvwx"):
    data = np.fromfile("input-" + m + ".bin", np.int32).reshape(432, -1)
    with Path("input-" + dest + ".bin").open("wb") as out:
        for row in data:
            r = int(row[0])
            x = row[1:8193].view(np.float32)
            low = x == np.float32(-1 + 2**-24)
            delta = np.random.default_rng(14252 + r).integers(1, 2049, int(low.sum()))
            x[low] = np.float32(-1) + delta.astype(np.float32) * np.float32(2**-24)
            idx = np.r_[np.sort(np.argsort(-x, kind="stable")[:2047]), 32767].astype(
                np.int32
            )
            if not r % 2:
                idx += 2**31 - 32768
            if m == "e":
                assert np.array_equal(idx, row[8193:])
            row[8193:] = idx
            print(dest, r, int(low.sum()), sha256(row.tobytes()).hexdigest())
            out.write(row.tobytes())
