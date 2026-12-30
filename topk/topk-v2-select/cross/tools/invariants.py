"""Check simplified ranks, exact aligned cuts and both repair contracts on small rows."""

from itertools import product


def main():
    assert __debug__
    seen = cuts = small = fallback = 0
    for n, k in [(8, 2), (9, 3)]:
        for a in product((-1, 0, 1), repeat=n):
            wins = sorted(range(n), key=lambda i: -a[i])[:k]
            for mid in range(n - 1):
                s = a[mid]
                if s != a[mid + 1]:
                    continue
                lo = max((i + 1 for i in range(mid) if a[i] != s), default=0)
                hi = next((i for i in range(mid, n) if a[i] != s), n)
                shifted = max([lo, k] + [i + 1 + k for i in range(mid) if a[i] < s])
                # Test both 2-wide and 4-wide vector alignment, all starts.
                for width in (2, 4):
                    for pad in range(width):
                        last = (hi + pad) // width * width - pad
                        for first in (
                            lo if sum(x > s for x in a) >= k else lo + k,
                            max(k, lo) if min(a[:k]) >= s else lo + k,
                            shifted,
                        ):
                            seen += 1
                            first = (first + pad + width - 1) // width * width - pad
                            if last > first and n - (last - first) < 2 * k:
                                fallback += 1
                                first = (
                                    lo + k + pad + width - 1
                                ) // width * width - pad
                            if last <= first:
                                continue
                            cuts += 1
                            assert first >= 0 and last <= n
                            assert all(i < first or i >= last for i in wins)
                            if n - (last - first) < 2 * k:
                                small += 1
                                assert first >= k and a[first - k : first] == (s,) * k
                                assert s == a[wins[-1]]
    assert cuts and small and fallback
    print(
        f"{seen} checks, {cuts} cuts, {fallback} guarded cases, {small} short repairs, 0 violations"
    )


if __name__ == "__main__":
    main()
