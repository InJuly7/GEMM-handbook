"""Audit fixed-shape runs from test.sh, then check each one-change edge."""

import gzip
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

out = Path(os.environ.get("OUT", "codex-output/humming-cuda/final"))
tools = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tools.parent))
import experiment_metadata
import driver
src = tools.parents[1] / "experiments/src/legacy/standalone"
cases = ("integer", "uniform")
rounds = ("fwd", "rev", "aa_fwd", "aa_rev")
names = ("mma", "wgmma", "stream_k", "group_m", "split_wait", "permute_b")
if "warpgroup_store.cu" in (out / "hashes.txt").read_text():
    names += ("warpgroup_store",)
edges = out / "edges"
edges.mkdir(exist_ok=True)
hashes = (out / "hashes.txt").read_text().splitlines()
if any(line.endswith("standalone/mma.cu") and line.split()[0] == driver.digest(src / "mma.cu")
       for line in hashes):
    for header in (driver.ROOT / "benchmark.hpp", src.parent / "cooperative.hpp"):
        assert f"{driver.digest(header)}  {header.relative_to(driver.ROOT.parents[1])}" in hashes, header
for line in hashes:
    digest, file = line.split()
    target = Path(file)
    for prefix in ("gemm/fp16/legacy", "gemm/fp16/experiments/src/legacy"):
        if target.is_relative_to(prefix):
            target = target.relative_to(prefix)
    if target.parts[0] == "tools":
        target = tools / target.relative_to("tools")
    elif target.parts[0] == "SM80":
        target = src.parent / "shared" / target.relative_to("SM80")
    elif target.parts[0] == "SM90":
        target = src.parent / target.relative_to("SM90")
    elif target.parts[0] in {"shared", "standalone", "cooperative.hpp"}:
        target = src.parent / target
    if file == "SM90/standalone/test.sh" and (out / "test.sh").is_file():
        target = out / "test.sh"  # Snapshot from before scripts moved to tools/.
    if target.suffix in {".cu", ".hpp"}:
        assert driver.matches_legacy(target, digest), file
    else:
        assert driver.digest(target) == digest, file


def samples(n, r, case):
    log = (out / f"{r}.{n}.log").read_text()
    assert "NVIDIA H20-3e" in log
    if n == "register_reuse":
        assert f"{case} count=33554432 nonfinite=0" in log
        rows = re.findall(r"samples_ms: (.*)", log)
        vals = [float(v) * 1000 for v in rows[cases.index(case)].split()]
        assert log.count(" PASS") == 2
    else:
        assert "SM=78 resident=2" in log and log.count(" PASS") == 2
        vals = list(
            map(float, re.search(rf"^{case} samples_us (.*)$", log, re.M)[1].split())
        )
    checks = re.findall(
        rf"^{case} count=33554432 (?:nonfinite=0 )?max_abs=([\d.e+-]+) rel_L2=([\d.e+-]+)",
        log,
        re.M,
    )
    assert len(checks) == (1 if n == "register_reuse" else 2)
    for worst, err in checks:
        assert 0 <= float(err) <= (0 if case == "integer" else 0.02)
        if case == "integer":
            assert float(worst) == 0
    assert len(vals) == 7 and min(vals) > 0
    return vals


data = {}
for i, n in enumerate(("register_reuse", *names)):
    sass = gzip.open(out / f"{n}.sass.gz", "rt").read()
    assert "LDGSTS" in sass
    assert ("HGMMA.64x64x16.F16" in sass) == (i >= 2)
    assert ("HMMA.16816.F16" in sass) == (i < 2)
    assert ("ATOM.E.ADD.F16x2" in sass) == (i >= 3)
    if i:
        assert '#include "../cooperative.hpp"' in (src / f"{n}.cu").read_text()
        mem = out / f"{n}.memcheck"
        if mem.exists():
            assert "ERROR SUMMARY: 0 errors" in mem.read_text()
    data[n] = {case: [samples(n, r, case) for r in rounds] for case in cases}

summary = {}
for n, measurements in data.items():
    summary[n] = {
        case: median(map(median, v)) / 1000 for case, v in measurements.items()
    }
    print(n, summary[n])


def noise(v):
    a, b = map(median, v[2:])
    return max(a, b) / min(a, b) - 1


for parent, child in zip(names, names[1:]):
    item = experiment_metadata.header(src / f"{child}.cu")
    assert item.baseline == parent
    edge = {
        k: os.path.relpath(src / f"{n}.cu", edges)
        for k, n in (("parent", parent), ("child", child))
    }
    edge["strategy"] = item.direction
    edge["cases"] = {}
    for case in cases:
        a, b = data[parent][case], data[child][case]
        edge["cases"][case] = dict(
            noise=max(noise(a), noise(b)),
            rounds=[
                dict(parent_ok=True, child_ok=True, parent_us=x, child_us=y)
                for x, y in zip(a[:2], b[:2])
            ],
        )
    path = edges / f"{parent}-{child}.json"
    path.write_text(json.dumps(edge, indent=2) + "\n")
    proc = subprocess.run(
        [
            sys.executable,
            ".agents/skills/kernel-decompose/scripts/check_step.py",
            str(path),
            "--case",
            "integer",
            "--case",
            "uniform",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    path.with_suffix(".txt").write_text(proc.stdout)
    if proc.returncode and "至少一轮未超过噪声" not in proc.stdout:
        raise RuntimeError(proc.stdout)
    summary[child]["passed"] = proc.returncode == 0
    print(child, "PASS" if proc.returncode == 0 else "No stable gain")

(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
