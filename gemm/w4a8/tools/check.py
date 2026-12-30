"""Audit the standalone specialization, paired CUDA events and target NCU launches."""
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

BASE = Path("gemm/w4a8")
MAIN = ("scalar", "bits", "table", "prmt")
CONTROLS = ("dp4a", "lop3", "ptx")
NAMES = (*MAIN, *CONTROLS, "original")
TAGS = ("fwd", "rev", "aa_fwd", "aa_rev")
CASES = ("unit", "mixed")
LIMIT = Fraction(1, 200)
# Humming 2c3631b original JIT, from kernel/common.cuh up to the exported constants.
DISPATCH = "585f0edf2f3cdcb189b4b529855e4540fd8cf115cd0964bbf2cab28d66fa6f84"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_paths(src):
    # Historical source.sha and nvcc comments predate the operator directory.
    return src, Path("W4A8") / src.relative_to(BASE)


def check_build(directory, src):
    recorded = (directory / "source.sha").read_text().strip()
    sha = digest(src)
    require(recorded in {f"{sha}  {path}" for path in source_paths(src)}, f"stale build of {src}")


def check_source(src, reference):
    s = src.read_text()
    specialization = s.split("#include <humming/kernel/common.cuh>")[1].split("#include <humming/kernel/process.cuh>")[0]
    normalized = re.sub(r"\s", "", specialization).replace('""', '')
    require(hashlib.sha256(normalized.encode()).hexdigest() == DISPATCH, f"dispatch changed in {src}")
    require(s.split("#include <humming/kernel/common.cuh>")[1] == reference and s.count("int main(") == 1,
            f"driver or kernel configuration changed in {src}")
    n, parent, strategy, title = s.splitlines()[1][3:].split(" | ")
    require(n == src.stem, src)
    if n != "original":
        decoder = s.split("__forceinline__ void decode(")[1].split("template <class T")[0]
        flags = {k for k, token in {
            "float": "__nv_cvt_float_to_fp8", "bits": "8 * e +", "table": "e * 0x08080800u",
            "shift": "m < 4 ? lo : hi", "perm": "__byte_perm(", "dp4a": "__dp4a(",
            "lop3": "lop3_and_or(", "ptx": "prmt("}.items() if token in decoder}
        expected = {"scalar": "float", "bits": "bits", "table": "table shift", "prmt": "table perm",
                    "dp4a": "table perm dp4a", "lop3": "table perm lop3", "ptx": "table ptx"}
        require(flags == set(expected[n].split()) and "decode(q, r, s[0]);" in s, f"unexpected decoder in {src}")
    return parent, strategy, title


def read_run(path, case, launch=(78, 384, 161792)):
    text = path.read_text()
    grid, threads, smem = launch
    require(f"M=4096 N=8192 K=8192 grid={grid} threads={threads} smem={smem} case={case}" in text, path)
    errs = re.findall(r"count=33554432 max_abs=(\S+) rel_l2=(\S+) upstream=exact", text)
    require(len(errs) == 2, path)
    for peak, rel in errs:
        require(0 <= float(peak) <= (2 if case == "mixed" else 0)
                and 0 <= float(rel) <= (0.003 if case == "mixed" else 0), path)
    us = list(map(float, re.search("warmup=5 runs=7 batch=3 samples_us: (.*)", text)[1].split()))
    require(len(us) == 7 and all(0 < x < math.inf for x in us), path)
    return us, tuple(max(float(x) for x in col) for col in zip(*errs))


def pair(out, src, strategy, parent, child, *, check_decode_role=False):
    cases = {}
    for c in CASES:
        def times(side, tag):
            return side["samples"][c][tag]
        noise = max(abs(median(times(v, "aa_rev")) / median(times(v, "aa_fwd")) - 1) for v in (parent, child))
        rounds = [dict(parent_ok=True, child_ok=True, parent_us=times(parent, t), child_us=times(child, t)) for t in TAGS[:2]]
        cases[c] = dict(noise=noise, rounds=rounds)
    edge = out / (src.stem + ".json")
    edge.write_text(json.dumps(dict(parent=os.path.relpath(parent["src"], out), child=os.path.relpath(src, out),
                                    strategy=strategy, cases=cases), indent=2))
    result = subprocess.run([sys.executable, ".agents/skills/kernel-decompose/scripts/check_step.py", str(edge),
                             "--case", "unit", "--case", "mixed", "--target-case", "mixed"], text=True, capture_output=True)
    edge.with_suffix(".log").write_text(result.stdout + result.stderr)
    require(not result.returncode or "至少一轮未超过噪声" in result.stderr, result.stderr)
    child["stable"] = result.returncode == 0
    child["cases"] = cases

    def mid(v):
        return median(Fraction(str(x)) for x in v)
    for c in cases.values():
        c["gain"] = [1 - mid(r["child_us"]) / mid(r["parent_us"]) for r in c["rounds"]]
    child["gain"] = mean(cases["mixed"]["gain"])
    if not check_decode_role:
        return
    if src.stem in MAIN:
        require(child["gain"] > LIMIT and child["stable"], f"rebuild from {child['parent']} before promoting {src}")
    elif child["gain"] > LIMIT and child["stable"]:
        raise ValueError(f"reassess {src} as a mainline candidate")


def verify(out):
    paths = [p for group in ("mainline", "controls", "reference") for p in (BASE / group).glob("*.cu")]
    sources = {p.stem: p for p in paths}
    require(set(sources) == set(NAMES) and len(paths) == len(NAMES), "unexpected versions")
    ref = sources["original"].read_text().split("#include <humming/kernel/common.cuh>")[1]
    headers = re.findall(r"^([0-9a-f]{64})  (third-party/.*)$", (out / "env.txt").read_text(), re.M)
    require(len(headers) == 4 and all(digest(Path(p)) == h for h, p in headers), "upstream header mismatch")
    cov = json.loads((out / "kda/coverage.json").read_text())
    rows = {}
    for n in NAMES:
        src = sources[n]
        role = "mainline" if n in MAIN else "controls" if n in CONTROLS else "reference"
        require(src.parent.name == role, src)
        parent, strategy, title = check_source(src, ref)
        expected = "-" if n in ("scalar", "original") else MAIN[MAIN.index(n)-1] if n in MAIN else "prmt"
        require(parent == expected, f"wrong parent for {n}")
        d = out / n
        check_build(d, src)
        row = dict(src=src, parent=parent, strategy=strategy, title=title, samples={}, error={}, sha=digest(src))
        for case in CASES:
            runs = [read_run(d / f"{t}-{case}.log", case) for t in TAGS]
            row["samples"][case] = dict(zip(TAGS, [r[0] for r in runs]))
            row["error"][case] = tuple(map(max, zip(*(r[1] for r in runs))))
            row[case] = median(runs[0][0] + runs[1][0])
        if parent != "-":
            pair(out, src, strategy, rows[parent], row, check_decode_role=True)
        sass, = [v for v in gzip.open(d / "sass.gz", "rt").read().split("Function : ") if v.startswith("_Z7humming")]
        require(sass.count("QGMMA.64x88x32.F32.E4M3.E4M3") == 32 and "UTMALDG" in sass and "UTMASTG" in sass, n)
        require(("IDP.4A" in sass) == (n in ("dp4a", "original")), f"unexpected dot path {n}")
        row["ops"] = {op: len(re.findall(r"\b" + op + r"\b", sass)) for op in ("QGMMA", "F2FP", "PRMT", "LOP3", "IDP")}
        row["code"] = re.findall(r"/\* (0x\w+) \*/", sass)
        require(row["code"], n)
        profile = (d / "profile.log").read_text()
        require((out / f"{n}.ncu-rep").stat().st_size and profile.count('Profiling "humming"') == 1
                and "case=mixed" in profile and "==PROF== Report:" in profile, n)
        require("humming<" in cov[n]["kernel"] and cov[n]["valid"] >= 118, n)
        row["coverage"] = cov[n]
        m = {v["name"]: v["value"] for v in json.loads((out / f"kda/metrics_all_{n}.json").read_text())}
        require((m["launch__grid_size"], m["launch__block_size"], m["launch__shared_mem_per_block_dynamic"]) ==
                (78, 384, 161792) and m["smsp__pcsamp_sample_count"] > 0, n)
        hotspots = (out / f"kda/stall_hotspots_{n}.txt").read_text()
        site = re.search(r"^  all warps +(.+?) +(\d+) +(\d+\.\d+%) +(\S+) +0x[0-9a-f]+ +(\S+)",
                         hotspots.split("Waiting, by site")[1], re.M)
        require(site, f"missing KDA wait site for {n}")
        row["wait"] = site.groups()
        row["metrics"] = m
        rows[n] = row
    return rows
