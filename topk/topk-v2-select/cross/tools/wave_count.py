"""Reconstruct the direct winner OR counts from ak2's four short inputs."""

from pathlib import Path
from csv import DictReader, DictWriter
import numpy as np

K = 2048


def direct(mode, r):
    n = (8188 if mode in "AR" else 16380) - r
    if mode in "RT":
        mask = np.zeros(n, dtype=bool)
        mask[np.arange(K) * (n - 1) // (K - 1)] = True
        return mask
    x = (((np.arange(n) * 77471 + r * 997) & 131071) - 65536).astype(np.float32)
    with np.errstate(over="ignore"):
        half = x.astype(np.float16).view(np.uint16)
    bins = np.where(half & 32768, ~half, half | 32768) >> 4
    threshold = np.partition(bins, n - K)[n - K]
    valid = bins >= threshold
    assert np.count_nonzero(bins == threshold) <= K and np.count_nonzero(valid) >= K
    return valid if valid.sum() == K else bins > threshold


def simulate(mode):
    scalar = packed = scalar_waves = packed_waves = 0
    for r in range(856):
        mask = direct(mode, r)
        rem = r % 4
        assert (len(mask) + rem) % 4 == 0
        work = np.zeros(8192 if mode in "AR" else 16384, dtype=bool)
        work[rem : rem + len(mask)] = mask
        lanes = work.reshape(-1, 64, 4)
        scalar += int(lanes.sum())
        packed += int(lanes.any(axis=2).sum())
        scalar_waves += int(lanes.any(axis=1).sum())
        packed_waves += int(lanes.any(axis=(1, 2)).sum())
    return dict(
        mode=mode,
        scalar=scalar,
        packed=packed,
        scalar_waves=scalar_waves,
        packed_waves=packed_waves,
        expected_delta=scalar_waves - packed_waves,
    )


def main():
    with Path("evidence/counters.csv").open() as f:
        counts = {
            (r["batch"], r["mode"], r["version"]): int(r["SQ_INSTS_LDS"])
            for r in DictReader(f)
            if r["stage"] == "ragged"
        }
    rows = []
    for m in "AORT":
        row = simulate(m)
        for b, base, n in [
            ("combo", "ay3", "d01"),
            ("combo", "d05", "d02"),
            ("compact", "b32", "c07"),
            ("compact", "c05", "c04"),
            ("short", "c05", "c04"),
            ("retest", "ay3", "d01"),
        ]:
            delta = counts[b, m, base] - counts[b, m, n]
            row[b + "_" + base + "_" + n] = delta
            if m in "RT":
                assert delta == row["expected_delta"]
        if m in "OT":
            assert row["packed"] == row["scalar"]
        print(row)
        rows.append(row)
    with Path("evidence/waves.csv").open("w") as f:
        csv = DictWriter(f, fieldnames=list(rows[0]))
        csv.writeheader()
        csv.writerows(rows)


if __name__ == "__main__":
    main()
