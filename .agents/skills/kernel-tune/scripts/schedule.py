#!/usr/bin/env python3
"""Print a balanced order for two independent runs. No device access."""

import argparse
import csv
import sys


def schedule(names, cycles=1):
    n = len(names)
    if n < 2 or any(not name.strip() for name in names) or n != len(set(names)):
        raise ValueError("至少提供两个不重名的版本")
    if cycles < 1:
        raise ValueError("cycles 必须为正数")
    # Williams rows, followed by their mirrors (also balances odd n).
    steps = [(i + 1) // 2 if i % 2 else -i // 2 for i in range(n)]
    for order, seq in [("forward", names), ("reverse", names[::-1])]:
        for r in range(2 * n * cycles):
            row = steps if r % (2 * n) < n else steps[::-1]
            for arm in (r % 2, 1 - r % 2):
                for slot, step in enumerate(row):
                    yield order, r, arm, slot, seq[(r + step) % n]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    try:
        records = schedule(args.names, args.cycles)
        first = next(records)
    except ValueError as err:
        parser.error(str(err))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("order", "round", "arm", "slot", "variant"))
    out.writerow(first)
    out.writerows(records)
