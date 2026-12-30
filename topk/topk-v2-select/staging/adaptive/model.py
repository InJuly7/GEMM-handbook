"""Independent positional model for 432 rows. Sizes repeat in cyclic cases."""

from functools import lru_cache
import numpy as np

N = 432
sizes = (1024, 1536, 1792, 2046, 2047, 2176, 2304, 2560, 3072)
patterns = ((1024, 3072), (1536, 2047), (2046, 2047), sizes)
versions = ("bs3", "g07", "g08", "g12", "g13", "g14")


def layout(length, pad):
    def group(center):
        return ((center + pad) & ~3) - pad

    legacy = [group((2 * g + 1) * (length // 8)) for g in range(4)]
    primary = [group((2 * g + 1) * length // 32) for g in range(16)]
    striped = [
        group((8 * g + step) * length // 128)
        for g in range(16)
        for step in (1, 3, 4, 7)
    ]

    def expand(bases, width):
        out = np.asarray(bases)[:, None] + np.arange(width)
        assert np.all(out[1:, 0] > out[:-1, -1])
        assert out.min() >= 0 and out.max() < length
        return out.ravel()

    return [
        expand(legacy, 64),
        expand(primary, 16),
        expand(primary, 64),
        expand(striped, 16),
    ]


def bounds():
    for pad in range(4):
        for length in range(4096, 12289 - pad):
            for centers, width in [
                (
                    [
                        ((2 * g + 1) * length // 32 + pad) // 4 * 4 - pad
                        for g in (0, 15)
                    ],
                    64,
                ),
                (
                    [
                        ((2 * g + 1) * (length // 8) + pad) // 4 * 4 - pad
                        for g in (0, 3)
                    ],
                    64,
                ),
                ([(s * length // 128 + pad) // 4 * 4 - pad for s in (1, 127)], 16),
            ]:
                assert centers[0] >= 0 and centers[-1] + width <= length
            assert length // 128 - 3 >= 16
            assert length // 16 - 3 >= 64
            assert length * 1024 < 2**32


@lru_cache(maxsize=2)
def ranks(seed):
    # For every queried position store its rank in the row permutation.
    offsets = [layout(8196, p) for p in range(4)]
    grids = [np.empty((N, n), np.int32) for n in (256, 256, 1024, 1024)]
    for r in range(N):
        inv = np.empty(8192, np.int32)
        inv[np.random.default_rng(seed + r).permutation(8192)] = np.arange(8192)
        for arr, pos in zip(grids, offsets[r % 4]):
            arr[r] = inv[pos]
    return grids


def metrics(case, k):
    pop = np.resize([k] if case == "single" else patterns[k], N)
    seed = 937215 if case == "holdout" else 20261230
    if case == "holdout":
        np.random.default_rng(seed).shuffle(pop)
    old, first, wide, sparse = [(arr < pop[:, None]).sum(axis=1) for arr in ranks(seed)]
    enough = pop >= 2047
    zone = (first >= 32) & (first < 64)
    assert (832 * 2047 + 8195) // 8196 == 208
    masks = [
        old >= 32,
        first >= 32,
        first >= 64,
        first >= 40,
        (first >= 64) | (zone & (wide >= 208)),
        (first >= 64) | (zone & (sparse >= 208)),
    ]
    return (
        int(enough.sum()),
        int(zone.sum()),
        [(int((ok & ~enough).sum()), int((~ok & enough).sum())) for ok in masks],
    )


if __name__ == "__main__":
    bounds()
    for case in ("single", "mix", "holdout"):
        for k in sizes if case == "single" else range(4):
            print(case, k, *metrics(case, k))
