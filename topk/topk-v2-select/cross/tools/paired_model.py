"""Count waves able to bypass all four visits, directly from the L/J/C/H/X inputs."""

from pathlib import Path
import numpy as np
import csv


def predict(mode, stripes=1):
    rows, width = (144, 819200) if mode == "L" else (856, 131072)
    active = full = fast = waves = uniform = checked = 0
    # The perturbations round to -1 at FP16. Every sampled point lies
    # between the C/L prefix and the final score, or within J's one bin.
    assert 3072 * 2**-24 < 2**-12
    for r in range(rows):
        n = width - r
        start = 3 if mode == "C" else r % 4
        mid = 3 * (n // 8)
        assert n // 8 > 8192 and (n // 8) * 7 + 7 < n - 1

        def disturbed(i):
            return i % 16 == 0 and ((i * 2654435761 + 37 * r) & 0xFFFFFFFF) % 3073 != 0

        if mode == "J" and (disturbed(mid) or disturbed(mid + 1)):
            continue
        active += 1
        count = (n + start) // 4
        same = np.ones(count, dtype=bool)
        if start:
            same[0] = False
        if mode == "J":
            positions = np.arange(0, n, 16, dtype=np.int64)
            positions = positions[
                ((positions * 2654435761 + r * 37) & 0xFFFFFFFF) % 3073 != 0
            ]
        elif mode == "X":
            positions = np.array([n // 2, n // 2 + 1])
        elif r >= 850:
            positions = np.arange(2048)
        else:
            positions = np.arange(8192)
            positions = positions[(positions * 37) % 3073 != 0]
        if mode == "J" or (mode != "X" and r < 850):
            positions = np.append(positions, n - 1 - (mode == "H"))
        indices = (positions + start) // 4
        same[indices[indices < count]] = False
        full += count
        # Full groups consume stripes at stride 1024 float4. A partial
        # final group checks only the lanes with all stripes present.
        step = 1024 * stripes
        whole, partial = divmod(count, step)
        end = whole * 1024 + max(0, partial - step + 1024)
        buf = np.zeros((whole + 1) * step, dtype=bool)
        buf[:count] = same
        grouped = buf.reshape(-1, stripes, 1024).all(axis=1).ravel()[:end]
        checked += end * stripes
        fast += int(grouped.sum()) * stripes
        groups = np.logical_and.reduceat(grouped, np.arange(0, end, 64))
        waves += len(groups)
        uniform += int(groups.sum())
    return dict(
        mode=mode,
        stripes=stripes,
        tail_vectors=full - checked,
        rows=rows,
        active_rows=active,
        full_vectors=full,
        fast_vectors=fast,
        waves=waves,
        all_fast_waves=uniform,
    )


if __name__ == "__main__":
    rows = [predict(m, g) for g in [1, 2, 3] for m in "CHJXL"]
    for name, subset in [
        ("paired", [r for r in rows if r["stripes"] == 1 and r["mode"] in "LJC"]),
        ("grouped", rows),
    ]:
        with Path(f"evidence/{name}_model.csv").open("w") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(subset)
    print("wave models", len(rows))
