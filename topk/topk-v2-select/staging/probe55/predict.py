"""Replay the branch on constant-length 8196-position compressed records."""

from pathlib import Path
import csv
import numpy as np


def run(folder):
    with open("predictions.csv", "w") as f, open("summary.csv", "w") as g:
        w = csv.writer(f)
        w.writerow(["mode", "id", "upper", "sample", "g32_prune", "g33_prune"])
        agg = csv.writer(g)
        agg.writerow(
            [
                "mode",
                "level",
                "high_sufficient",
                "narrow_ok",
                "narrow_fail",
                "wide_needed",
                "wide_extra",
            ]
        )
        labels = {}
        for m in "abefpqrstwx":
            rows = np.fromfile(folder / f"input-{m}.bin", np.int32).reshape(432, -1)
            assert sorted(rows[:, 0]) == list(range(432))
            x = np.ascontiguousarray(rows[:, 1:8193]).view(np.float32)
            delta = 4096 - ((x + 1) * 2**24).astype(np.int32)
            assert delta.min() >= 0 and delta.max() < 4096
            count = (delta < 2048).sum(axis=1)
            lane = np.arange(64)
            offset = rows[:, 0, None] % 4
            pivots = 1024 * (2 * (lane // 16) + 1)
            first = pivots + 4 * (lane % 16) - offset
            assert first.min() >= 0 and first.max() + 3 < 8192
            idx = first[:, :, None] + np.arange(4)
            samples = (delta[np.arange(432)[:, None, None], idx] < 2048).sum(
                axis=(1, 2)
            )
            ok = count >= 2047
            flags = []
            for gate in (192, 320):
                prune = samples * 8196 >= gate * 2047
                flags.append(prune)
                agg.writerow(
                    [
                        m,
                        gate,
                        ok.sum(),
                        (prune & ok).sum(),
                        (prune & ~ok).sum(),
                        (~prune & ~ok).sum(),
                        (~prune & ok).sum(),
                    ]
                )
            for i, rid in enumerate(rows[:, 0]):
                w.writerow([m, rid, count[i], samples[i], *(int(q[i]) for q in flags)])
            labels[m] = sorted(zip(rows[:, 0], count, samples))
        for m in "bqs":
            assert labels[m] == labels["a"]
        for m in "prtw":
            assert labels[m] == labels["e"]


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
