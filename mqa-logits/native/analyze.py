"""Offline verification. See native/README.md for complete and interrupted batches."""

import csv
import gzip
import hashlib
import math
import re
import subprocess
import sys
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median, quantiles, mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from diagnostics import counters, predict, TCC
from extended import derive, GROUPS
from analyze import write_csv

names = [
    "",
    "v1",
    "v2",
    "N3P128",
    "v3",
    "v4",
    "v12",
    "N3P256",
    "N2P128",
    "N3P64",
    "N2P32",
]
ids = range(2, 11)
orders = ("forward", "reverse")


def geometry(i, L):
    name = names[i]
    if name.startswith("N"):
        rows = int(name[1])
        grid = 30 // rows * min((L + 3) // 4, int(name[3:]))
        return grid, 256, rows
    if i == 1:
        return 30 * L, 64, 1
    return (7680, 64, 1) if i == 2 else (3840, 64, 2)


def timing(root, L, z):
    checks = {}
    data = defaultdict(list)
    for order in orders:
        path = root / f"{order}-{L}-{z}.log"
        log = path.read_text()
        assert (
            "arch=gfx938" in log and f"prefix_tokens={L * 64 - 576 if z else 0} " in log
        )
        found = []
        sequence = iter(
            (r, p ^ (r & 1), i, 32)
            for r in range(31)
            for p in range(2)
            for i in (ids if order == "forward" else ids[::-1])
        )
        for line in log.splitlines():
            if line.startswith("CHECK "):
                info = dict(x.split("=") for x in line.split()[1:])
                i = int(info.pop("v"))
                found.append(i)
                assert checks.setdefault(i, info) == info
                assert info["errors"] == "0" and int(info["kept"]) == (
                    15465 if z else 1920 * L - 1815
                )
                assert (int(info["grid"]), int(info["block"])) == geometry(i, L)[:2]
            if line.startswith("TIME "):
                _, r, p, i, n, t = line.split()
                a = tuple(map(int, (r, p, i, n)))
                if next(sequence, None) != a or not 0 < float(t) < math.inf:
                    raise ValueError((path, line))
                data[int(i), order, int(p)].append(float(t))
        assert found == list(range(1, 11)) and next(sequence, None) is None
    results = {}
    for i in ids:
        row = dict(pages=L, mode=z, name=names[i], **checks[i])
        samples = []
        for o in orders:
            a, b = (data[i, o, j] for j in range(2))
            assert len(a) == len(b) == 31
            samples.extend(a)
            row[o] = median(a)
            row[o + "_copy"] = median(b)
            row[o + "_aa_pct"] = abs(median(b) / median(a) - 1) * 100
        d = quantiles(samples, n=10, method="inclusive")
        row.update(
            us=median(samples),
            p10=d[0],
            p90=d[8],
            tf=(1920 * L - 1815) * 8192 / median(samples) / 1e6,
        )
        results[i] = row
    return results


def compare(t, a, b):
    x, y = t[a], t[b]
    gains = [(1 - y[o] / x[o]) * 100 for o in orders]
    noise = max(z[o + "_aa_pct"] for z in (x, y) for o in orders)
    return dict(
        pages=x["pages"],
        mode=x["mode"],
        base=x["name"],
        target=y["name"],
        forward=gains[0],
        reverse=gains[1],
        mean_pct=mean(gains),
        aa_pct=noise,
        stable=min(gains) > noise,
        pass_gate=min(gains) > noise and mean(gains) > 0.5,
        speedup=x["us"] / y["us"],
    )


def model(i, L, z):
    g, b, r = geometry(i, L)
    if b == 64:
        return predict(int(names[i][1:]), L, z)
    R = 30 * L
    w = 4 * R + 4 * (270 if z else R) - 90
    pages = R // r
    setup = 4 * r + (r + 1) // 2
    rd = setup * g + 13 * pages
    lds = (setup + 4 * (4 * r + 4 * r)) * g + (8 + 8 * r) * pages
    # Empirical checks for the two fixed shapes and this build only. The final
    # page is partial in both shapes, so the constant tail is not identifiable.
    empty = (-L % 4) * (30 // r)
    if r == 3:
        valu, salu, branch, smem = (
            414 * g + 921 * pages,
            600 * g + 370 * pages,
            78 * g + 134 * pages,
            28 * g,
        )
    else:
        valu, salu, branch, smem = (
            335 * g + 652 * pages,
            482 * g + 274 * pages,
            61 * g + 94 * pages,
            24 * g,
        )
    return dict(
        SQ_INSTS_VALU=valu - 900 + 2 * empty - (37 * (R - 270) if z else 0),
        SQ_INSTS_SALU=salu + 10 * empty,
        SQ_INSTS_BRANCH=branch + 2 * empty,
        SQ_INSTS_SMEM=smem,
        SQ_INSTS_VMEM_RD=rd,
        SQ_INSTS_VMEM_WR=w,
        SQ_INSTS_LDS=lds,
        TA_FLAT_READ_WAVEFRONTS=rd - 8 * pages,
        TA_FLAT_WRITE_WAVEFRONTS=w,
    )


def read(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        assert len(set(reader.fieldnames)) == len(reader.fieldnames)
        return list(reader)


def mangled(i):
    _, block, rows = geometry(i, 1769)
    if block == 256:
        return f"_ZN5mqa{i:02d}42paged_mqa_logits_grouped_native_fp8_kernelILi6ELi{rows}EEE"
    return f"_ZN5mqa{i:02d}6kernelE"


def check_symbol(i, symbol, hip):
    _, block, rows = geometry(i, 1769)
    if hip:
        ok = symbol.startswith(mangled(i))
    else:
        name = f"mqa{i:02d}::"
        name += (
            f"paged_mqa_logits_grouped_native_fp8_kernel<6,{rows}>("
            if block == 256
            else "kernel("
        )
        ok = symbol.removeprefix("void ").replace(" ", "").startswith(name)
    if not ok:
        raise ValueError(f"{names[i]} wrong symbol: {symbol}")


def instructions(i, asm):
    symbols = re.split(rf"^{mangled(i)}\w+:", asm, flags=re.M)
    if len(symbols) != 2:
        raise ValueError(f"{names[i]} found {len(symbols) - 1} definitions")
    body = symbols[1].split(".Lfunc_end")[0]
    counts = Counter(re.findall(r"^\t([a-z]\w+)", body, re.M))
    if counts["v_mmac_f32_16x16x32_fp8_fp8"] != 32 * geometry(i, 1769)[2]:
        raise ValueError(f"{names[i]} wrong static MMAC count")
    return counts


def pmcs(folder, L, z, t, groups=(*TCC, *GROUPS)):
    combined = {}
    rows = []
    R = 30 * L
    for group in groups:
        hip = group in TCC
        path = folder / ("raw" if hip else "verified") / f"{group}-{L}-{z}"
        log = (path / "run.log").read_text()
        assert ("HIP_PROF:finish" if hip else "9 contexts collected") in log, path
        assert (f" {L} 3 {z} pmc" if hip else f'"{L}" "3" "{z}" "pmc"') in log
        recs = read(path / ("metrics.csv" if hip else "out.csv"))
        assert len(recs) == 9, path
        for i, x in zip(ids, recs):
            g, b, r = geometry(i, L)
            check_symbol(i, x["KernelName"], hip)
            assert int(x["Index"]) == (i - 2 if hip else 6 * (i - 1) - 1)
            assert x["gpu-id"] == ("3" if hip else "5")
            assert (int(x["grd"]), int(x["wgr"]), int(x["wave_size"])) == (g * b, b, 64)
            assert int(x["lds"]) == int(t[i]["lds"]) and x["scr"] == "0", (
                path,
                i,
                x["lds"],
                t[i]["lds"],
            )
            out = combined.setdefault(
                i, dict(pages=L, mode=z, name=names[i], R=R, grid=g, block=b, rows=r)
            )
            for k in ("lds", "scr", "sgpr", "arch_vgpr"):
                assert out.setdefault(k, int(x[k])) == int(x[k])
            if hip:
                events = counters(x, group)
            else:
                keys = (path / "input.txt").read_text().splitlines()[0].split()[1:]
                assert set(keys) == set(list(x)[17:])
                assert "SQ_WAVES" in keys
                assert (
                    "SQ_INSTS_MMOP_FP8" if group == "math" else "SQ_INSTS_VMEM_WR"
                ) in keys
                assert all(re.fullmatch(r"\d+(?:\.0+)?", x[k]) for k in keys)
                events = {k: int(x[k].split(".")[0]) for k in keys}
                events.update(derive(group, events))
            expected = dict(
                SQ_WAVES=g * b // 64,
                SQ_INSTS_MMOP=R * 32,
                SQ_INSTS_MMOP_FP8=R * 32,
                SQ_ACTIVE_INST_MMOP=R * 64,
                **model(i, L, z),
            )
            if b == 256:
                # Fit with N3P64/N3P128 at L=1769. Cross-check the other groups/lengths.
                expected["SQ_LDS_BANK_CONFLICT"] = 384 * r * g + 192 * (R // r)
            for k in ("SQ_INSTS_VALU", "SQ_ACTIVE_INST_VALU"):
                if k in out:
                    expected[k] = out[k]
            for k, val in expected.items():
                if k in events and events[k] != val:
                    raise ValueError((path, i, k, val, events[k]))
            rows.append(dict(pages=L, mode=z, name=names[i], group=group, **events))
            for k, v in events.items():
                out.setdefault(k.removesuffix("_sum"), v)
    return rows, combined


def verify(root):
    log = (root / "raw/env.log").read_text()
    files = dict((n, h) for h, n in re.findall(r"^([0-9a-f]{64})  (\S+)$", log, re.M))
    for n, h in files.items():
        if n in ("bench", "standalone"):
            continue
        data = (
            subprocess.check_output([sys.executable, "native/build.py"])
            if n == "bench.cpp"
            else Path(n).read_bytes()
        )
        assert hashlib.sha256(data).hexdigest() == h, n
    required = {
        "demos/" + x + ".cpp" for x in ("native", "v1", "v2", "v3", "v4", "v12")
    }
    required.update(
        (
            "native/build.py",
            "native/collect.sh",
            "tools/build.py",
            "tools/extra.sh",
            "tools/measure.inc",
            "bench.cpp",
            "bench",
            "standalone",
        )
    )
    assert required <= files.keys(), required - files.keys()
    if (root / "verified/environment.log").exists():
        assert files["bench"] in (root / "verified/environment.log").read_text()
    for z in (0, 1):
        assert (
            "native correctness=PASS errors=0"
            in (root / f"raw/standalone-{z}.log").read_text()
        )
    with gzip.open(root / "raw/bench.s.gz", "rt") as f:
        asm = f.read()
    parts = {i: instructions(i, asm) for i in ids}
    keys = sorted(set().union(*parts.values()))
    branches = []
    for i in ids:
        body = re.split(rf"^{mangled(i)}\w+:", asm, flags=re.M)[1].split(".Lfunc_end")[
            0
        ]
        source = "unknown"
        counts = Counter()
        for line in body.splitlines():
            if line.startswith("\t.loc"):
                source = line.split(";")[-1].split(":")[0].split("/")[-1]
            if line.startswith("\ts_cbranch"):
                counts[source] += 1
        branches.append(dict(name=names[i], total=sum(counts.values()), **counts))
    write_csv(root / "branches.csv", branches)
    write_csv(
        root / "isa.csv",
        [dict(name=names[i], **{k: v[k] for k in keys}) for i, v in parts.items()],
    )


def main(root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(root)
    times = []
    gains = []
    passes = []
    pmc = []
    for L in (1769, 256):
        for z in (0, 1):
            t = timing(root / "raw", L, z)
            times.extend(t.values())
            gains.extend(
                compare(t, a, b)
                for a, b in [
                    (2, 3),
                    (3, 4),
                    (4, 5),
                    (3, 6),
                    (3, 7),
                    (3, 8),
                    (3, 9),
                    (8, 10),
                    (10, 6),
                    (3, 10),
                    (7, 4),
                    (8, 4),
                ]
            )
    write_csv(root / "times.csv", times)
    write_csv(root / "comparisons.csv", gains)
    if "--timing-only" in sys.argv:
        print(len(times), "timings verified, no PMC requested")
        return
    events = [x["name"] for x in read(Path("evidence/catalog.csv"))]
    for L in (1769, 256):
        for z in (0, 1):
            groups = (*TCC, *GROUPS)
            partial = "--partial" in sys.argv and (L, z) == (256, 1)
            if partial:
                groups = (
                    *TCC,
                    *(
                        g
                        for g in GROUPS
                        if (root / f"verified/{g}-256-1/out.csv").exists()
                    ),
                )
                print("Partial short Z capture:", groups)
            rows, combined = pmcs(root, L, z, timing(root / "raw", L, z), groups)
            passes.extend(rows)
            for x in combined.values():
                assert len(events) == 58 and (partial or set(events) <= x.keys())
                x.update({k + "_per_R": x[k] / x["R"] for k in events if k in x})
                pmc.append(x)
    write_csv(root / "passes.csv", passes)
    write_csv(root / "pmc.csv", pmc)
    print(
        len(times),
        "timings",
        len(passes),
        "profiles",
        len(events),
        "events",
        sum(all(p[k] == 0 for p in pmc if k in p) for k in events),
        "all zero",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
