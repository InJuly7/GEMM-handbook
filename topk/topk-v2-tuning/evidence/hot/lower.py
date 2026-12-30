"""One immutable record (id + active prefix + NumPy reference) per original row."""

from pathlib import Path
import numpy as np
from hashlib import sha256

R = 432
pop = np.resize([1024, 1536, 1792, 2046, 2047, 2176, 2304, 2560, 3072], R)


def record(r, k):
    x = np.full(8192, np.float32(-1 - 2**-23), np.float32)
    i = np.random.default_rng(325634 + r).permutation(8192)[:k]
    x[i] = np.float32(-1 + 2**-12) - np.float32(2**-24) * (
        (np.arange(k) * 37) % 2048
    ).astype(np.float32)
    idx = np.r_[np.sort(np.argsort(-np.r_[x,np.full(24575,-1,np.float32)], kind="stable")[:2047]), 32767].astype(np.int32)
    if not r % 2:
        idx += 2**31 - 32768
    return np.int32(r).tobytes() + x.tobytes() + idx.tobytes()


ids = np.arange(R)
rng = np.random.default_rng(325634)
order = np.argsort(pop, kind="stable")
for mode, seq in zip(
    "hijklmn", [ids, rng.permutation(R), order, order[::-1], ids, ids, ids[::-1]]
):
    with Path(f"input-{mode}.bin").open("wb") as fp:
        for r in seq:
            k = {"l": 2047, "m": 1536}.get(mode, int(pop[r]))
            row = record(int(r), k)
            print(mode, r, k, sha256(row).hexdigest())
            fp.write(row)
