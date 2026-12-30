"""Predict the raw short-cut opportunities for the concentrated C fixture."""

from pathlib import Path
import csv


def positions(groups):
    for r in range(850):
        length = 131072 - r
        # All finite inputs here round to the same half. The terminal infinity
        # is never sampled. The first probe therefore becomes the raw pivot.
        start = length // (groups * 2)
        code = (start * 37) % 3073 if start < 8192 else 0
        yield start, code == 0


rows = []
for name, groups in [("s36", 1), ("s39", 32), ("s40", 4), ("s41", 8)]:
    probes = list(positions(groups))
    rows.append(
        dict(
            version=name,
            groups=groups,
            per_group=32 // groups,
            first_min=min(i for i, _ in probes),
            first_max=max(i for i, _ in probes),
            same_as_bulk=sum(eq for _, eq in probes),
        )
    )
with Path("evidence/probes.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
