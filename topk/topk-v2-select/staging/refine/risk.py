"""Evaluate the exact probability of an attempted histogram for two models."""

from math import comb, ceil
import numpy as np


def indices(groups, pad):
    centers = 2 * np.arange(groups) + 1
    centers = centers * (8196 // 8) if groups == 4 else centers * 8196 // (2 * groups)
    aligned = (centers + pad) // 4 * 4 - pad
    ix = (aligned[:, None] + np.arange(256 // groups)).ravel()
    assert ix.min() >= 0 and ix.max() < 8192 and len(set(ix)) == 256
    return ix


def contiguous(groups, k, need):
    counts = []
    for pad in range(4):
        hits = np.zeros(8192, dtype=int)
        hits[indices(groups, pad)] = 1
        acc = np.cumsum(np.r_[0, hits, hits[: k - 1]])
        counts.append((acc[k:] - acc[:-k]) >= need)
    assert np.shape(counts) == (4, 8192)
    return float(np.mean(counts))


def shuffled(k, need):
    return sum(comb(k, j) * comb(8192 - k, 256 - j) for j in range(need, 257)) / comb(
        8192, 256
    )


if __name__ == "__main__":
    print(
        "| 上沿项数 | 随机 bs3、g07 | 随机 g08 | 随机 g09 | 连续 bs3 | 连续 g07 | 连续 g08 | 连续 g09 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    thresholds = [ceil(x * 2047 / 8196) for x in (128, 256, 224)]
    assert thresholds == [32, 64, 56]
    for k in [1024, 1536, 1792, 2046, 2047, 2176, 2304, 2560, 3072]:
        rates = (
            [shuffled(k, n) for n in thresholds]
            + [contiguous(4, k, 32)]
            + [contiguous(16, k, n) for n in thresholds]
        )
        print(f"| {k} | " + " | ".join(f"{r:.2%}" for r in rates) + " |")
