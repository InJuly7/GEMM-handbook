"""Check a complete restoration chain. Keep a failed speed comparison as data."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import textwrap

import leet_lineage
from lineage import TRACKS, inventory, verify_product, verify_sources, verify_threshold

CASES = ("integer", "uniform")
TAGS = ("fwd", "rev", "aa_fwd", "aa_rev")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def read_trial(log):
    text = log.read_text()
    require("M=4096 N=8192 K=8192" in text and "FAIL" not in text, log)
    batches = re.findall(r"warmup=5 runs=7 batch=3 samples_ms: (.*)", text)
    require(len(batches) == 2, log)
    result = {}
    for case, batch in zip(CASES, batches):
        checks = re.findall(rf"{case} count=33554432 nonfinite=0 max_abs=(\S+) rel_L2=(\S+) PASS", text)
        require(len(checks) == 2, log)
        for absolute, rel in checks:
            require(math.isfinite(float(absolute)) and float(rel) <= 0.02, log)
            if case == "integer":
                require(float(absolute) == 0 and float(rel) == 0, log)
        values = [float(x) for x in batch.split()]
        require(len(values) == 7 and all(math.isfinite(x) and x > 0 for x in values), log)
        result[case] = dict(ms=values, rel=max(float(row[1]) for row in checks))
    return result


def check_edge(out, parent, child, strategy, runs):
    # Use a paired retest only if both sides were timed together, on identical sources.
    pair = (parent.stem, child.stem)
    batches = [out.parent / tag / out.name for tag in ("paired", "last", "extra")]
    extra = next((d for d in batches if all((d / n / "fwd.log").exists() for n in pair)), None)
    retested = extra is not None
    if retested:
        runs = {}
        for n in pair:
            require((extra / n / "source.sha").read_bytes() == (out / n / "source.sha").read_bytes(), n)
            runs[n] = {t: read_trial(extra / n / f"{t}.log") for t in TAGS}
    cases = {}
    for case in CASES:
        def times(name, tag):
            return [x * 1000 for x in runs[name][tag][case]["ms"]]

        noise = max(abs(median(times(n, "aa_rev")) / median(times(n, "aa_fwd")) - 1)
                    for n in [parent.stem, child.stem])
        rounds = [dict(parent_ok=True, child_ok=True, parent_us=times(parent.stem, tag),
                       child_us=times(child.stem, tag)) for tag in TAGS[:2]]
        cases[case] = dict(noise=noise, rounds=rounds,
                           aa={n: [median(times(n, tag)) for tag in TAGS[2:]] for n in pair})
    record = dict(parent=os.path.relpath(parent, out), child=os.path.relpath(child, out),
                  strategy=strategy, cases=cases, batch=extra.parent.name if retested else "main")
    edge = out / f"{child.stem}.json"
    edge.write_text(json.dumps(record, indent=2))
    cmd = [sys.executable, ".agents/skills/kernel-decompose/scripts/check_step.py", str(edge),
           "--case", "integer", "--case", "uniform", "--target-case", "uniform"]
    res = subprocess.run(cmd, text=True, capture_output=True)
    edge.with_suffix(".log").write_text(res.stdout + res.stderr)
    if res.returncode and "未超过噪声" not in res.stderr:
        raise ValueError(res.stderr)
    return not res.returncode


def check_config(name, s, parent, plan, configs):
    # Several template parameters describe the same layout or warpgroup partition.
    allowed = {
        "storage": "SMEM_REUSE_MODE_ID", "stages": "NUM_STAGES",
        "unroll-consumer": "CONSUMER_STAGE_UNROLL", "cta": "BLOCK_SHAPE_M BLOCK_SHAPE_N",
        "warp": "NUM_THREADS NUM_MATH_THREADS NUM_LOAD_THREADS",
        "ss": "MMA_TYPE_ID", "square-ss": "MMA_TYPE_ID", "mbar": "USE_TMA",
        "tma-a": "USE_TMA_A", "tma-b": "USE_TMA_B", "tma-scale": "USE_TMA_BS",
        "tma-c": "USE_TMA_C", "roles": "USE_WARP_SPEC NUM_THREADS PRODUCER_REGISTERS CONSUMER_REGISTERS",
        "unroll-producer": "PRODUCER_STAGE_UNROLL", "budget": "PRODUCER_REGISTERS CONSUMER_REGISTERS",
        "raster": "RASTER_GROUP_M", "square-group": "RASTER_GROUP_M", "work": "USE_STREAM_K",
        "square-k": "USE_STREAM_K", "square-wait": "WGMMA_SPLIT_ISSUE_WAIT",
    }
    defs = dict(re.findall(r"^#define HUMMING_(\w+) (\S+)", s, re.M))
    configs[name] = defs
    if parent != "-":
        before = configs[parent]
        diff = {k for k in defs.keys() | before.keys() if defs.get(k) != before.get(k)}
        require(diff == set(allowed.get(plan[name]["point"].removeprefix("control-"), "").split()), (name, diff))
    if name == "h12_stream":
        # All 85 keyed defines emitted by the dense JIT, excluding the driver debug flag.
        signature = json.dumps(sorted((k, v) for k, v in defs.items() if k != "DEBUG_KERNEL"))
        require(hashlib.sha256(signature.encode()).hexdigest() == "8f043ce18ef7efa3cac0a43154e5282d5dac151ab15e148abd08b33e29a5cf7b",
                "Humming specialization diverged from the captured dispatch")
        require("Shape<64, 256, 32>" in s and "Shape<64, 64, 32>" in s and "Grid = 156;" in s, name)


def check_target(name, sass, metrics):
    if name in ("l29_copy_order", "l_ref"):
        require(all(x in sass for x in ("HMMA.", "LDSM.", "LDGSTS.", "SHFL.", "STG.E.128")), name)
        require(metrics["sm__sass_inst_executed_op_ldgsts_cache_bypass.sum"] == 16777216, name)
        require(metrics["launch__shared_mem_per_block_dynamic"] == 50688, name)
    if name == "h12_stream":
        require(all(x in sass for x in ("HGMMA.", "UTMALDG.5D", "UTMASTG.3D", "UTMAREDG.3D.ADD",
                                       "USETMAXREG.", "UTMAPF.L2.2D", "UTMAPF.L2.4D")), name)
        require(metrics["smsp__sass_inst_executed_op_tma_red.sum"] == 155, name)
    if name == "h11a_atomic":
        require(metrics["smsp__sass_inst_executed_op_tma_red.sum"] == 0, name)


def verify(track, root, timing_only=False):
    out = root / track
    files = inventory(track)
    plan = json.loads(Path("gemm/fp16/tools/coverage.json").read_text())[track]
    require(set(files) == set(plan), f"source inventory mismatch {set(files)^set(plan)}")
    if track == "humming":
        verify_sources(files, plan)
    elif track == "leet":
        leet_lineage.verify_sources(files, plan)
    configs = {}
    runs, rows, keys = {}, {}, set()
    for name, spec in plan.items():
        src = files[name]
        s = src.read_text()
        name2, parent, strategy, title = s.splitlines()[1][3:].split(" | ")
        require(name == name2 and parent == spec["parent"] and strategy == spec["strategy"], src)
        require(spec["point"] not in keys and spec["source"] and title, src)
        keys.add(spec["point"])
        if track in ("humming", "experiments"):
            check_config(name, s, parent, plan, configs)
        require(s.count("int main(") == 1 and '#include "' not in s, src)
        d = out / name
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        measured = (d / "source.sha").read_text().split()[0]
        if digest != measured and track == "experiments":
            # Moving the archive changed only the build command in the two comment lines.
            lines = s.splitlines()
            require(lines[3].startswith("// nvcc ") and lines[4].startswith("// "), src)
            command = (lines[3] + " " + lines[4][3:]).replace("/experiments/", "/")
            lines[3:5] = textwrap.wrap(command, 150, subsequent_indent="// ", break_on_hyphens=False)
            require(hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest() == measured, src)
        else:
            require(digest == measured, src)
        sass = gzip.open(d / "sass.gz", "rt").read()
        require("code for sm_90a" in sass, src)
        if track == "humming":
            verify_product(name, sass, spec)
        if track == "leet" and timing_only:
            leet_lineage.verify_product(src, sass)
        runs[name] = {t: read_trial(d / f"{t}.log") for t in TAGS}
        row = dict(parent=parent, strategy=strategy, title=title, sha256=digest, measured=measured)
        for case in CASES:
            v = [x for t in TAGS[:2] for x in runs[name][t][case]["ms"]]
            row[case] = dict(ms=median(v), low=min(v), high=max(v),
                             rel=max(runs[name][t][case]["rel"] for t in TAGS))
        if parent != "-":
            require(parent in rows, f"unknown or forward parent {parent}")
            require(strategy not in ("baseline", "reference"), src)
            row["passed"] = check_edge(out, files[parent], src, strategy, runs)
        else:
            require(strategy in ("baseline", "reference"), src)
        if not timing_only:
            coverage = json.loads((out / "kda" / "coverage.json").read_text())[name]
            raw = json.loads((out / "kda" / f"metrics_all_{name}.json").read_text())
            metrics = {x["name"]: x["value"] for x in raw}
            check_target(name, sass, metrics)
            if track == "leet":
                leet_lineage.verify_product(src, sass, metrics)
            require(coverage["valid"] >= 118 and metrics["smsp__pcsamp_sample_count"] > 0, name)
            require((out / f"{name}.ncu-rep").stat().st_size > 0, name)
            log = (d / "profile.log").read_text()
            require(log.count("==PROF== Profiling") == 1 and "==PROF== Report:" in log
                    and "M=4096 N=8192 K=8192" in log, name)
            require((out / "kda" / f"stall_hotspots_{name}.txt").stat().st_size > 0, name)
            if track in ("humming", "experiments"):
                grid = int(re.search(r"Grid = (\d+)", s)[1])
                threads = int(re.search(r"kNumThreads = (\d+)u;", s)[1])
                require("humming<" in coverage["kernel"], name)
            else:
                grid, threads = (4096 if name in ("l00_thread4", "p00_thread4") else 2048), 256
                require("gemm" in coverage["kernel"], name)
            require(metrics["launch__grid_size"] == grid and metrics["launch__block_size"] == threads, name)
        rows[name] = row
        print(name, row["uniform"]["ms"], row.get("passed", strategy))
    if track in ("leet", "humming"):
        verify_threshold(plan, {n: json.loads((out / f"{n}.json").read_text())["cases"]
                                for n in rows if "passed" in rows[n]})
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("--out", type=Path, default=Path("codex-output/fp16"))
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    verify(args.track, args.out, args.timing_only)
