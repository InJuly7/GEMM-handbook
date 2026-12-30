"""Enumerate every four-key multiplicity vector for a 12-value thread."""

from itertools import product
from math import comb


def verify():
    seen = 0
    for votes in product(range(13), repeat=4):
        if sum(votes) > 12:
            continue
        seen += 1
        packed = sum(x << (8 * i) for i, x in enumerate(votes))
        lo = (packed & 255) | ((packed & 0xFF00) << 8)
        hi = ((packed >> 16) & 255) | ((packed >> 8) & 0xFF0000)
        assert (lo, hi) == (votes[0] + (votes[1] << 16), votes[2] + (votes[3] << 16))
        assert max(lo, hi) * 1024 < 2**32
        assert max(votes) * 1024 < 65536
    assert seen == comb(16, 4)
    return seen


if __name__ == "__main__":
    print(verify())
