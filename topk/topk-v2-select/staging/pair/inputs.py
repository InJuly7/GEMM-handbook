"""Hold all high positions fixed, change only the filling keys."""

from pathlib import Path
from hashlib import sha256
import numpy as np
import csv

with open("pairs.csv", "w") as fp:
    writer = csv.writer(fp)
    writer.writerow(
        ["mode", "id", "key_hits", "word_hits", "first_word", "top_word", "sha256"]
    )
    for mode, parent in zip("pqrstyz", "eaeaeae"):
        data = np.fromfile("input-" + parent + ".bin", np.int32).reshape(432, -1)
        with Path("input-" + mode + ".bin").open("wb") as out:
            for row in data:
                r = int(row[0])
                x = row[1:8193].view(np.float32)
                low = x == np.float32(-1 + 2**-24)
                if mode in "pqrs":
                    # d=4095 and 4094 share one word, d=4095 and 4093 do not.
                    delta = 1 + (np.flatnonzero(low) % 2) * (1 if mode in "pq" else 2)
                else:
                    rand = np.random.default_rng(85490 + r)
                    amount = 0.5 if mode in "ty" else 0.35
                    delta = np.where(
                        rand.random(int(low.sum())) < amount,
                        1,
                        rand.integers(1, 2049, int(low.sum())),
                    )
                x[low] = np.float32(-1) + delta.astype(np.float32) * np.float32(2**-24)
                best = np.r_[
                    np.sort(np.argsort(-x, kind="stable")[:2047]), 32767
                ].astype(np.int32)
                if not r % 2:
                    best += 2**31 - 32768
                if parent == "e":
                    assert np.array_equal(row[8193:], best)
                row[8193:] = best
                dist = 4096 - ((x + 1) * 2**24).astype(np.int32)
                lane = np.arange(64)
                idx = (lane // 16 * 2 + 1) * 1024 - r % 4 + lane % 16 * 4
                word = dist // 2
                eq = word[idx] == word[idx + 1]
                key = dist[idx] == dist[idx + 1]
                writer.writerow(
                    [
                        mode,
                        r,
                        int(key.sum()),
                        int(eq.sum()),
                        int(word[idx[eq][0]]) if eq.any() else -1,
                        int(np.argmax(np.bincount(word))),
                        sha256(row.tobytes()).hexdigest(),
                    ]
                )
                out.write(row.tobytes())
