"""Determine when changing the 64-probe threshold changes the selected word."""

import csv
from pathlib import Path

records = list(csv.DictReader(Path("../pair/data/pairs.csv").open()))
with open("threshold.csv", "w") as fp:
    writer = csv.writer(fp)
    writer.writerow(["mode", "accepted_4", "accepted_8", "new_accepts", "new_nonmax"])
    for m in "pqrtyz":
        rows = [r for r in records if r["mode"] == m]
        assert len(rows) == 432
        four = [r for r in rows if int(r["word_hits"]) >= 4]
        eight = [r for r in four if int(r["word_hits"]) >= 8]
        new = [r for r in four if int(r["word_hits"]) < 8]
        writer.writerow(
            [
                m,
                len(four),
                len(eight),
                len(new),
                sum(r["first_word"] != r["top_word"] for r in new),
            ]
        )
