"""Compare logical atomic vote counts at the block and per-wave granularity."""

import sys
from pathlib import Path
import numpy as np
import csv


def selected(pairs):
    vote = (pairs[:, :, 0] < 2048) & (pairs[:, :, 0] == pairs[:, :, 1])
    word = pairs[np.arange(len(pairs)), vote.argmax(axis=1), 0]
    return np.where(vote.sum(axis=1) >= 8, word, -1)


def run(folder):
    with Path("votes.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["mode", "id", "block_on", "wave_on", "block_updates", "wave_updates"]
        )
        for m in "abefpqrtwx":
            data = np.fromfile(folder / f"input-{m}.bin", np.int32).reshape(432, -1)
            for row in data:
                r = int(row[0])
                x = row[1:8193].view(np.float32)
                dist = 4096 - ((x + 1) * 2**24).astype(np.int32)
                assert dist.min() >= 0 and dist.max() < 4096
                pad = r % 4
                words = np.full(12288, 2048, np.int32)
                words[pad : pad + 8192] = dist // 2
                stripe = words.reshape(3, 16, 64, 4)
                lane = np.arange(64)
                probes = words[
                    ((2 * (lane // 16) + 1) * 1024 + 4 * (lane % 16))[:, None]
                    + np.arange(4)
                ]
                block = selected(probes[None])[0]
                wave = selected(stripe[0])

                def updates(hot):
                    hit = stripe == hot
                    return 8192 - int(hit.sum()) + int(hit.any(axis=(0, 3)).sum())

                w.writerow(
                    [
                        m,
                        r,
                        int(block >= 0),
                        int((wave >= 0).sum()),
                        updates(block),
                        updates(wave[None, :, None, None]),
                    ]
                )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
