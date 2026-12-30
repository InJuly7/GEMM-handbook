"""Replay the 64 probes and count hot-bin updates on the CPU, without a GPU."""

import sys
import csv
from pathlib import Path
import numpy as np
from hashlib import sha256


def estimate(folder):
    logs = {m: [] for m in "abefuvwx"}
    records = {}
    for path in (Path("../packed/results/records.txt"), Path("data/spread.txt")):
        for line in path.read_text().splitlines():
            m, row, pop, key = line.split()
            records[m, int(row)] = key
    with open("estimates.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["mode", "id", "pairs", "distance", "votes", "thread_add", "group_add"]
        )
        lane = np.arange(64)
        for m, counts in logs.items():
            data = np.fromfile(folder / f"input-{m}.bin", np.int32).reshape(432, -1)
            for row in data:
                rid = int(row[0])
                assert sha256(row.tobytes()).hexdigest() == records[m, rid]
                pad = rid % 4
                # The central four 64-value windows precede the deleted plateau.
                ix = (2 * (lane // 16) + 1) * (8196 // 8) - pad + 4 * (lane % 16)
                assert ix.min() >= 0 and ix.max() + 3 < 8192
                x = row[1:8193].view(np.float32)
                dist = 4096 - ((x + 1) * 2**24).astype(np.int32)
                assert dist.min() >= 0 and dist.max() < 4096
                equal = dist[ix] == dist[ix + 1]
                hits = int(equal.sum())
                hot = dist[ix[np.argmax(equal)]] if hits >= 8 else -1
                matches = np.zeros(12288, dtype=bool)
                if hot >= 0:
                    matches[pad : pad + 8192] = dist == hot
                active = matches.reshape(3, 1024, 4).any(axis=(0, 2))
                votes, threads, groups = (
                    int(matches.sum()),
                    int(active.sum()),
                    int(active.reshape(32, 32).any(axis=1).sum()),
                )
                writer.writerow([m, rid, hits, hot, votes, threads, groups])
                counts.append([hits, hot, votes, threads, groups])
            stats = np.array(counts)
            if m in "abef":
                assert stats[:, 0].min() >= 8 and np.all(stats[:, 1] == 4095)
            else:
                assert stats[:, 0].max() < 8 and np.all(stats[:, 1] == -1)
    for a, b in [("a", "b"), ("u", "v")]:
        assert sorted(logs[a]) == sorted(logs[b])


if __name__ == "__main__":
    estimate(Path(sys.argv[1]))
