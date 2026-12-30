"""Compare naturally paired records with 2046 and 2047 high scores."""

from pathlib import Path
import csv
import numpy as np


def analyze(folder):
    a = np.fromfile(folder / "input-a.bin", np.int32).reshape(432, -1)
    e = np.fromfile(folder / "input-e.bin", np.int32).reshape(432, -1)
    assert np.array_equal(a[:, 0], e[:, 0])
    with open("adjacent.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            ["id", "extra_position", "sampled", "hits_a", "hits_e", "same_probes"]
        )
        for r in range(3, 432, 9):
            assert a[r, 0] == r
            x, y = [row[1:8193].view(np.float32) for row in [a[r], e[r]]]
            diff = np.flatnonzero(x != y)
            assert len(diff) == 1
            upper = np.float32(-1 + 2049 * 2**-24)
            assert (x >= upper).sum() == 2046 and (y >= upper).sum() == 2047
            lane = np.arange(64)
            idx = ((2 * (lane // 16) + 1) * 1024 + 4 * (lane % 16) - r % 4)[
                :, None
            ] + np.arange(4)
            assert len(np.unique(idx)) == 256
            same = np.array_equal(x[idx], y[idx])
            assert same == (diff[0] not in idx)
            w.writerow(
                [
                    r,
                    diff[0],
                    int(not same),
                    (x[idx] >= upper).sum(),
                    (y[idx] >= upper).sum(),
                    int(same),
                ]
            )


if __name__ == "__main__":
    import sys

    analyze(Path(sys.argv[1]))
