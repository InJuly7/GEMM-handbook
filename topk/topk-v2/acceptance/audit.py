"""Cross-check independent HCU runs, pinned endpoints and raw timing without the generator."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import isclose
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "evidence"
REV = "236bc3a6ced0abc3bb79f025cdd46e0946796759"
PARENT = "9a0f4fa266292d293f55f0d6357a353f4df624fd"


def compare_upstream(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True)

    def clean(code):
        return re.sub(r"//[^\n]*", "", code).split()

    assert git("rev-parse", REV + "^").strip() == PARENT
    mapped = 0
    for line in (DATA / "upstream/source.sha").read_text().splitlines():
        digest, path = line.split()
        if path.startswith("sg/"):
            assert sha256(git("show", REV + ":" + path[3:]).encode()).hexdigest() == digest
            mapped += 1
    assert mapped == 6
    for name, rev in [("r00", PARENT), ("r22", REV)]:
        src = (ROOT / f"restore/{name}.cu").read_text()
        path = f"{rev}:python/sglang/kernels/jit/"
        impl = git("show", path + "include/sgl_kernel/deepseek_v4/topk_impl.cuh")
        kernel = git("show", path + "csrc/deepseek_v4/topk_v2.cuh")
        start = impl.index("namespace sglang {")
        body = impl[start:impl.index("\n#ifndef USE_ROCM\n// ----------------", start)]
        assert src.count(body) == 1, name
        for begin, end in [("namespace sglang {", "/// Metadata"),
                           ("struct TopKRaggedParams", "\n#ifndef USE_ROCM"),
                           ("template <typename F>", "template <bool kPDL, TopKMode")]:
            start = kernel.index(begin)
            assert kernel[start:kernel.index(end, start)] in src, name
        entry = "template <bool kPDL, bool kExactLowIdx>\nTOPK_KERNEL void topk_ragged_kernel"
        start = kernel.index(entry)
        original = kernel[start:kernel.index("\n/**", start)]
        start = src.index(entry)
        extracted = src[start:src.index("\n#endif", src.index("void topk_repair_kernel", start))+7]
        assert clean(extracted) == clean(original), name
        assert "topk_ragged_kernel<false,true><<<rows,1024>>>(p)" in src
        assert "topk_repair_kernel<<<blocks,1024>>>(p, rows)" in src
        capacity, grid = ("rows", "std::min(rows,4*kOccupancy*cu)") if rev == REV else (
            "std::min(rows,cu)", "std::min(rows,cu)")
        assert f"p.capacity = {capacity};" in src and f"unsigned blocks = {grid};" in src
        print(name, "upstream kernel match", rev)


def programs():
    sources = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in ROOT.rglob("*.cu")}
    passed = {}
    for line in (HERE / "self.log").read_text().splitlines():
        path, digest, exe, cases, status = line.split()
        assert path not in passed and re.fullmatch("[a-f0-9]{64}", exe)
        assert (cases, status) == ("B+C", "ok")
        passed[path] = digest
    assert sources == passed, set(sources.items()) ^ set(passed.items())
    expected_reports = {Path(path).stem for path in sources}
    assert len(expected_reports) == len(sources)
    for path in sources:
        text = (ROOT / path).read_text()
        if "smem.num_greater" in text:
            assert "smem.greater[atomicAdd(&smem.num_greater" in text, path
    checked = set()
    for log in HERE.glob("*.log"):
        if log.name == "self.log":
            continue
        device, header, *rows = log.read_text().splitlines()
        assert "gfx938" in device and "multi_processor_count=72" in device
        assert header == "rows [226, 226, 34, 34] indices per library 1064960"
        for row in rows:
            lib, digest, status, *counts = row.split()
            name = Path(lib).stem
            expected = [222, 222, 34, 34] if name == "x_allscan" else [143, 143, 24, 24]
            assert status == "ok" and list(map(int, counts)) == expected, name
            build = DATA / log.stem / (name + ".sha")
            (cu_hash, cu), so, _ = [s.split() for s in build.read_text().splitlines()]
            assert sources[cu] == cu_hash and so == [digest, lib], name
            checked.add(cu)
    assert checked == set(sources), set(sources) - checked
    print("standalone + independent oracle + binary match", len(checked))
    return expected_reports


def timings():
    with (DATA / "times.csv").open() as stream:
        table = {(r["batch"], r["mode"], r["version"]): r for r in csv.DictReader(stream)}
    samples = defaultdict(list)
    for direction in ("forward", "reverse"):
        for path in DATA.glob(f"*/{direction}-?.log"):
            case = path.stem[-1]
            for line in path.read_text().splitlines():
                if not line.startswith("time "):
                    continue
                _, lib, i, tag, value = line.split()
                key = path.parent.name, case, Path(lib).stem
                group = samples[key, direction, tag]
                assert int(i) == len(group) and Fraction(value) > 0, key
                group.append(Fraction(value))
    assert {k for k, _, _ in samples} == table.keys()
    stats = {}
    for key, row in table.items():
        med, noise = [], []
        for direction in ("forward", "reverse"):
            a, b = [samples[key, direction, tag] for tag in "01"]
            assert len(a) == len(b) >= 3
            med.append(median(a))
            noise.append(abs(median(b) / median(a) - 1))
            assert isclose(med[-1], float(row[direction]), rel_tol=1e-12), key
        assert isclose(max(noise), float(row["noise"]), abs_tol=1e-12), key
        stats[key] = med, max(noise)
    print("verified timings", sum(map(len, samples.values())), "groups", len(stats))
    return stats, samples


def reports(expected, route, stats, samples):
    catalog = json.loads((DATA / "catalog.json").read_text())
    assert set(catalog) == expected
    assert {n for n, r in catalog.items() if r["role"] == "主线"} == set(route)
    assert {n for n, r in catalog.items() if r["role"] == "还原"} == {f"r{i:02}" for i in range(23)}
    assert {n for n, r in catalog.items() if not r["parent"]} == {"p00", "r00"}
    for chain in [route, [f"r{i:02}" for i in range(23)]]:
        for a, b in zip(chain, chain[1:]):
            assert catalog[b]["parent"] == a
    stable = edges = 0
    index = (ROOT / "reports/route.md").read_text()
    for name, row in catalog.items():
        parent, batch = row["parent"], row["batch"]
        report = ROOT / row["report"]
        assert report == ROOT / f"reports/{name}.md" and f"]({name}.md)" in index
        text = report.read_text()
        assert f"../{row['path']}#L{row['line']}" in text and row["lesson"] in text
        key = (batch, "C", name)
        us = median(samples[key, "forward", "0"] + samples[key, "reverse", "0"])
        assert f"]({name}.md) | {float(us):.2f} |" in text, name
        if not parent:
            continue
        path = DATA / f"steps/{name}.json"
        step = json.loads(path.read_text())
        assert step["strategy"] == row["lesson"]
        case = step["cases"]["C"]
        pkey = (batch, "C", parent)
        noise = max(stats[key][1], stats[pkey][1])
        assert isclose(case["noise"], noise, abs_tol=1e-12)
        assert len(case["rounds"]) == 2
        for side, k in [("parent", pkey), ("child", key)]:
            assert (path.parent / step[side]).resolve() == ROOT / catalog[k[-1]]["path"]
            for order, raw in zip(("forward", "reverse"), case["rounds"]):
                assert raw[side + "_ok"] is True
                assert list(map(float, samples[k, order, "0"])) == raw[side + "_us"], name
        gains = [1 - y / x for x, y in zip(stats[pkey][0], stats[key][0])]
        assert f"{float(gains[0]):+.3%} / {float(gains[1]):+.3%}" in text, name
        stable += min(gains) > noise
        edges += 1
    print("per-version reports", len(expected), "pairs", edges, "above noise", stable)


def counters(stats):
    with (DATA / "counters.csv").open() as stream:
        table = {(r["batch"], r["mode"], r["version"], r["stage"]): r
                 for r in csv.DictReader(stream)}
    assert len(table) == 2 * len(stats)
    passes = 0
    for batch, case in sorted({(b, c) for b, c, _ in stats}):
        for kind in ("pmc", "pmc-read", "pmc-write"):
            path = DATA / batch / f"{kind}-{case}"
            order = [Path(s.split()[1]).stem for s in (path / "run.log").read_text().splitlines()
                     if s.startswith("ok ")]
            assert sorted(order) == sorted(k for b, c, k in stats if (b, c) == (batch, case))
            with (path / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 2 * len(order)
            for i, raw in enumerate(rows):
                stage = ("ragged", "repair")[i % 2]
                assert f"topk_{stage}_kernel" in raw["KernelName"]
                row = table[batch, case, order[i // 2], stage]
                assert int(raw["grd"]) == int(row["grid"]) * 1024
                assert raw["lds"] == row["lds"] and raw["scr"] == row["scratch"]
                if kind == "pmc":
                    for key in ("SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_WR", "SQ_LDS_BANK_CONFLICT",
                                "SQ_WAIT_INST_LDS", "SQ_INSTS_VALU", "SQ_INSTS_LDS"):
                        assert raw[key] == row[key], (path, i, key)
                else:
                    read = kind == "pmc-read"
                    op = "RDREQ" if read else "WRREQ"
                    def total(suffix):
                        pattern = rf"TCC_EA1?_{op}{suffix}\[\d+\]"
                        return sum(int(v) for k, v in raw.items() if re.fullmatch(pattern, k))
                    units = 2 * total("") - total("_32B") if read else total("") + total("_64B")
                    assert 32 * units == int(row["read_bytes_model" if read else "write_bytes_model"])
                passes += 1
    print("verified profiler launches", passes)
    with (DATA / "waits.csv").open() as stream:
        merged = {(r["version"], r["stage"]): r for r in csv.DictReader(stream)}
    assert set(merged) == {(k, s) for b, c, k, s in table if b == "final" and c == "C"}
    for kind in ("waits", "math"):
        path = DATA / "waits" / kind
        names = [Path(s.split()[1]).stem for s in (path / "run.log").read_text().splitlines()
                 if s.startswith("ok ")]
        with (path / "out.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(merged) == 2 * len(set(names))
        for i, row in enumerate(rows):
            stage = ("ragged", "repair")[i % 2]
            assert f"topk_{stage}_kernel" in row["KernelName"]
            record = merged[names[i // 2], stage]
            for k, v in row.items():
                if k.startswith("SQ_"):
                    assert record[k] == v, (path, i, k)
    print("verified rocprof launches", 2 * len(merged))


def edge(stats, batch, a, b):
    (x, nx), (y, ny) = [stats[batch, "C", k] for k in (a, b)]
    gain = [1 - v / u for u, v in zip(x, y)]
    mean = sum(gain) / 2
    print(batch, a, b, *(f"{float(z):+.4%}" for z in (*gain, mean, max(nx, ny))))
    return mean > Fraction(1, 200) and min(gain) > max(nx, ny)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable Python assertions")
    if len(sys.argv) > 1:
        compare_upstream(sys.argv[1])
    expected = programs()
    stats, samples = timings()
    counters(stats)
    route = "p00 p01 p02 p03 p04 p05 q06 q07 q08 q09".split()
    for parent, child in zip(route, route[1:]):
        assert edge(stats, "final", parent, child)
    # Isolating the hint transmission from its consumer requires the clean batch.
    assert not edge(stats, "clean", "p04", "y_hint")
    assert edge(stats, "clean", "y_hint", "p05")
    reports(expected, route, stats, samples)
