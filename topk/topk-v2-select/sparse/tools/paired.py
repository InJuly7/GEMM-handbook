"""Validate two-order HIP events, A/A controls and per-library rocprof traces."""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from statistics import median


def hashes(manifests, roots):
    files = {}
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            key, name = line.split()
            base = Path(name).name
            files[base] = key
            if name == "bench" or name.endswith(".so"):
                if len(sys.argv) < 2:
                    continue
                paths = [Path(sys.argv[1]) / base]
            else:
                paths = [Path(root) / name for root in roots] + [
                    Path(root) / base for root in roots
                ]
            assert any(
                p.is_file() and sha256(p.read_bytes()).hexdigest() == key for p in paths
            ), name
    return files


def idle(log, n):
    assert (
        len(
            re.findall(
                r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%", log.read_text(), re.M
            )
        )
        == n
    ), log


def time_data(d, suffix, libs, rounds, header, balanced=False):
    times = defaultdict(list)
    for o, order in enumerate(["forward", "reverse"]):
        log = iter((d / f"{order}-{suffix}.log").read_text().splitlines())
        seq = libs[:: 1 - 2 * o]
        for line in header:
            assert line in next(log)
        for n in seq:
            line = next(log)
            assert line.startswith(f"ok ./{n}.so ") and "capacity 72 blocks" in line
            if balanced and len(seq) == 2:
                assert " 144 294912 " in line
        for t in range(rounds):
            for a in range(2):
                for slot in range(len(seq)):
                    if balanced and len(seq) == 6:
                        slot = (
                            t + [0, 1, 5, 2, 4, 3][slot if t % 12 < 6 else 5 - slot]
                        ) % 6
                    elif balanced and len(seq) == 4:
                        slot = (t + [0, 1, 3, 2][slot if t % 8 < 4 else 3 - slot]) % 4
                    elif balanced:
                        assert len(seq) == 2
                        slot = (slot + t + (t // 2) % 2) % 2
                    n = seq[slot]
                    tag, val = next(log).rsplit(" ", 1)
                    assert tag == f"time ./{n}.so {t} {(t + a) % 2}" and float(val) > 0
                    times[o, n, (t + a) % 2].append(float(val))
        for t in range(9):
            for n in seq:
                assert next(log).startswith(f"stage ./{n}.so {t} ")
        assert next(log, None) is None
    return times


def metric(v, n):
    return median(v[0, n, 0] + v[1, n, 0])


def diff(v, base, n):
    gains = [1 - median(v[o, n, 0]) / median(v[o, base, 0]) for o in range(2)]
    noise = max(
        abs(1 - median(v[o, k, 1]) / median(v[o, k, 0]))
        for o in range(2)
        for k in (base, n)
    )
    g = sum(gains) / 2
    label = (
        "持平"
        if abs(g) <= 0.005
        else (
            "提速"
            if min(gains) > noise
            else ("回退" if max(gains) < -noise else "未稳定")
        )
    )
    return f"{gains[0]:+.3%} / {gains[1]:+.3%} | {g:+.3%} | {noise:.3%} | {label}"


def trace(a, n, files, sign):
    assert (a / f"{n}.exit").read_text() == "0\n"
    for row in (a / f"{n}.hash").read_text().splitlines():
        key, file = row.split()
        assert files[file] == key
    log = (a / f"{n}.log").read_text()
    assert sign in log and not re.search(
        r"terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:",
        log,
        re.I,
    )
    rows = list(csv.DictReader((a / f"{n}.csv").open()))
    assert len(rows) == 78
    assert len({(r["queue-id"], r["gpu-id"], r["pid"]) for r in rows}) == 1
    for j, row in enumerate(rows):
        assert ("topk_repair_kernel" if j % 2 else "topk_ragged_kernel") in row[
            "KernelName"
        ]
        assert row["wgr"] == "1024" and row["grd"] == (
            "147456" if sign.startswith("phase") else "876544"
        )
        assert int(row["BeginNs"]) < int(row["EndNs"])
    return [
        median(
            (int(r["EndNs"]) - int(r["BeginNs"])) / 1000 for r in rows[12 + i : 60 : 2]
        )
        for i in (0, 1)
    ]
