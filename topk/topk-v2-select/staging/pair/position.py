"""Move the one threshold-sensitive row, retaining all other records."""

import csv
import sys
from pathlib import Path
import numpy as np
from hashlib import sha256

folder = Path(sys.argv[1])
data = np.fromfile("input-q.bin", np.int32).reshape(432, -1)
rows = [r for r in csv.DictReader((folder / "pairs.csv").open()) if r["mode"] == "q"]
assert [int(row["id"]) for row in rows if int(row["word_hits"]) < 16] == [359]
assert all(
    int(row["word_hits"]) >= 8 and row["first_word"] == row["top_word"] for row in rows
)
for i, row in enumerate(rows):
    assert int(row["id"]) == int(data[i, 0]) == i
    assert sha256(data[i].tobytes()).hexdigest() == row["sha256"]
for tag, where in zip("ijk", [0, 216, 431]):
    arr = np.insert(np.delete(data, 359, axis=0), where, data[359], axis=0)
    assert np.array_equal(data, arr[np.argsort(arr[:, 0])])
    arr.tofile("input-" + tag + ".bin")
