"""Predict the aligned gap from the input formulas, independently of the HIP outputs."""

from collections import Counter
import csv
import gzip
from pathlib import Path
from hashlib import sha256
import argparse

VERSIONS = "ak2 b28 b31 b32 b36 b37 b38".split()


def predict(m, r, base):
    n = 131072 - r
    left = 3 if m == "C" else r % 4
    if m == "C":
        lo = 8192
        hi = n - 1
    elif m == "J":
        # All sampled values round to -1 at half precision. Lane 8 is 3*pitch.
        mid = 3 * (n // 8)

        def changed(i):
            return not i % 16 and ((i * 2654435761 + 37 * r) & 0xFFFFFFFF) % 3073 != 0

        if changed(mid) or changed(mid + 1):
            return 0, 0
        lo = mid
        while not changed(lo - 1):
            lo -= 1
        hi = mid + 2
        while not changed(hi):
            hi += 1
    else:
        return 0, 0
    first = (left + lo + (2048 if base else 0) + 3) & ~3
    last = (left + hi) & ~3
    return first - left, max(0, last - first)


def verify(live):
    folder = Path("evidence/metadata")
    if live:
        for line in (folder / "scripts.sha").read_text().splitlines():
            digest, f = line.split()
            path = Path(f)
            if not path.exists():
                path = Path("..") / path
            assert sha256(path.read_bytes()).hexdigest() == digest
        logs = (folder / "metadata.log").read_text().splitlines()
        assert "pci_bus_id=192," in logs[0] and len(logs) == 22
        with gzip.open(folder / "rows.csv.gz", "rt") as f:
            raw = list(csv.DictReader(f))
        rows = {(row["mode"], row["version"], int(row["row"])): row for row in raw}
        assert len(rows) == len(raw) == len(VERSIONS) * (850 + 2 * 856)
    for m in "CDJ":
        count = 850 if m == "C" else 856
        for base in [True, False]:
            freq = Counter()
            for r in range(count):
                split, skip = predict(m, r, base)
                freq[skip] += 1
                if live:
                    for v in ["ak2"] if base else VERSIONS[1:]:
                        row = rows[m, v, r]
                        assert int(row["length"]) == 131072 - r
                        assert int(row["start"]) == (3 if m == "C" else r % 4)
                        assert int(row["hint"]) == int(rows[m, "ak2", r]["hint"]) > 0
                        assert (int(row["split"]), int(row["skip"])) == (split, skip), (
                            row,
                            split,
                            skip,
                        )
            if live:
                for v in ["ak2"] if base else VERSIONS[1:]:
                    (digest,) = {
                        p.read_text().splitlines()[1].split()[0]
                        for p in Path("evidence").glob("*/" + v + ".sha")
                    }
                    assert any(
                        s.startswith(f"{m} {v} {digest} {count} ok ") for s in logs
                    )
            print(
                m,
                "ak2" if base else "folded",
                "rows",
                count,
                "shortened",
                count - freq[0],
                "items",
                sum(n * k for k, n in freq.items()),
                "range",
                min(freq),
                max(freq),
                "histogram",
                dict(sorted(freq.items())) if len(freq) < 10 else "see rows",
            )
    if live:
        print("phase transitions verified", len(rows))


if __name__ == "__main__":
    assert __debug__
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-only", action="store_true")
    verify(not ap.parse_args().predict_only)
