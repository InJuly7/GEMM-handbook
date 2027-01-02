"""Check a complete restoration chain. Keep a failed speed comparison as data."""
import argparse
from decimal import Decimal
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from runpy import run_path
from statistics import median
import subprocess
import sys

import leet_lineage
import driver
from standalone import kernel_name
from experiment_metadata import header, previous_source
from lineage import BATCHES, HISTORY, MAINLINE, NEW, PLAN, ROUTE, ROUTE_BASE, TRACKS, inventory, verified_digest, verify_product, verify_sources, verify_historical_threshold

ADMISSION = run_path(".agents/skills/kernel-tune/scripts/compare.py")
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


def check_edge(out, files, parent, child, strategy, runs, active=False):
    # Use a paired retest only if both sides were timed together, on identical sources.
    pair = (parent, child)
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
                    for n in [parent, child])
        rounds = [dict(parent_ok=True, child_ok=True, parent_us=times(parent, tag),
                       child_us=times(child, tag)) for tag in TAGS[:2]]
        cases[case] = dict(noise=noise, rounds=rounds,
                           aa={n: [median(times(n, tag)) for tag in TAGS[2:]] for n in pair})
    record = dict(parent=os.path.relpath(files[parent], out), child=os.path.relpath(files[child], out),
                  strategy=strategy, cases=cases, batch=extra.parent.name if retested else "main")
    edge = out / f"{child}.json"
    edge.write_text(json.dumps(record, indent=2))
    if active:
        data = json.loads(edge.read_text(), parse_float=Decimal)
        data.update(parent=parent, child=child)
        results, decision = ADMISSION["evaluate"](data, {"uniform"}, {"integer"})
        lines = [f"{k}: G={float(v[2]):+.5%}, N={float(v[3]):.5%}, {v[4]}" for k, v in results.items()]
        edge.with_suffix(".log").write_text("\n".join([*lines, decision, "本次计时不证明独立复测通过."]) + "\n")
        return decision.startswith("主测提速")
    cmd = [sys.executable, ".agents/skills/kernel-decompose/scripts/check_step.py", str(edge),
           "--case", "integer", "--case", "uniform", "--target-case", "uniform"]
    res = subprocess.run(cmd, text=True, capture_output=True)
    edge.with_suffix(".log").write_text(res.stdout + res.stderr)
    if res.returncode and "未超过噪声" not in res.stderr:
        raise ValueError(res.stderr)
    return not res.returncode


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


def checked_batch(track):
    files = inventory(track)
    plan = PLAN[track]
    # Validate direct changes, including unmeasured intermediate
    # sources. A retained step can span several independent configuration deltas.
    require(set(files) == set(plan), f"source inventory mismatch {set(files)^set(plan)}")
    if track in ("humming", "experiments"):
        verify_sources(files, plan)
    elif track == "leet":
        leet_lineage.verify_sources(files, plan)
    return files, plan


def verify(track, root, timing_only=False):
    out = root / track
    main_only = track == "mainline"
    if main_only:
        # Validate the original sources by family, but pair the current route in
        # one pass.
        for batch in BATCHES:
            checked_batch(batch)
        files = inventory("mainline")
        plan = {n: PLAN[ROUTE[n]["batch"]][n] if n in HISTORY else {
            "parent": ROUTE_BASE[n], "strategy": "+".join(ROUTE[n]["strategies"]),
            "source": str(src), "point": n, "group": "mainline",
        } for n, src in files.items()}
    else:
        files, plan = checked_batch(track)
    runs, rows, keys = {}, {}, set()
    for name, spec in plan.items():
        family = ROUTE[name]["batch"] if main_only else track
        src = files[name]
        s = src.read_text()
        if name in HISTORY or name in NEW:
            name2, parent, strategy, title = s.splitlines()[1][3:].split(" | ")
        else:
            name2, _, parent, strategy, title = header(src)
        require(name == name2 and parent == spec["parent"] and strategy == spec["strategy"], src)
        require((family, spec["point"]) not in keys and spec["source"] and title, src)
        keys.add((family, spec["point"]))
        if main_only:
            parent = ROUTE_BASE[name]
            strategy = "+".join(ROUTE[name]["strategies"]) or "baseline"
        driver.verify_layout(src)
        d = out / name
        manifest = (d / "source.sha").read_text().splitlines()
        measured = manifest[0].split()[0]
        digest = verified_digest(src, family, measured)
        if measured != digest:
            require(root.resolve() == Path("codex-output/fp16").resolve() and len(manifest) == 1,
                    f"stale capture for {src}, rebuild with the shared driver")
        if digest != measured and src.parent.name in ("controls", "restore"):
            # Keep archived summaries and report titles byte-for-byte stable.
            title = previous_source(src).decode().splitlines()[1].split(" | ")[-1]
        sass = gzip.open(d / "sass.gz", "rt").read()
        require("code for sm_90a" in sass, src)
        if family in ("humming", "experiments"):
            verify_product(src, sass)
        if family == "native":
            require(all(k in sass for k in ("gemm_fp16_" + name, "HGMMA.", "LDGSTS.", "STG."))
                    and "LDSM." not in sass, name)
        if family == "leet" and timing_only:
            leet_lineage.verify_product(src, sass)
        runs[name] = {t: read_trial(d / f"{t}.log") for t in TAGS}
        row = dict(parent=parent, strategy=strategy, title=title, sha256=digest, measured=measured)
        if measured == digest:
            row["headers"] = driver.check_capture(src, manifest)
        for case in CASES:
            v = [x for t in TAGS[:2] for x in runs[name][t][case]["ms"]]
            row[case] = dict(ms=median(v), low=min(v), high=max(v),
                             rel=max(runs[name][t][case]["rel"] for t in TAGS))
        if parent != "-":
            require(parent in rows, f"unknown or forward parent {parent}")
            require(strategy not in ("baseline", "reference"), src)
            row["passed"] = check_edge(out, files, parent, name, strategy, runs,
                                       active=main_only or track in ("humming", "experiments"))
            if main_only:
                row["historical_parent"] = spec["parent"]
        else:
            require(strategy in ("baseline", "reference"), src)
        if not timing_only:
            coverage = json.loads((out / "kda" / "coverage.json").read_text())[name]
            raw = json.loads((out / "kda" / f"metrics_all_{name}.json").read_text())
            metrics = {x["name"]: x["value"] for x in raw}
            check_target(name, sass, metrics)
            if family == "leet":
                leet_lineage.verify_product(src, sass, metrics)
            require(coverage["valid"] >= 118 and metrics["smsp__pcsamp_sample_count"] > 0, name)
            require((out / f"{name}.ncu-rep").stat().st_size > 0, name)
            log = (d / "profile.log").read_text()
            require(log.count("==PROF== Profiling") == 1 and "==PROF== Report:" in log
                    and "M=4096 N=8192 K=8192" in log, name)
            require((out / "kda" / f"stall_hotspots_{name}.txt").stat().st_size > 0, name)
            if family in ("humming", "experiments"):
                grid = int(re.search(r"Grid = (\d+)", s)[1])
                threads = int(re.search(r"Threads = (\d+),", s)[1])
                require(coverage["kernel"].startswith(kernel_name(src) + "("), name)
            else:
                grid, threads = (4096 if name in ("l00_thread4", "p00_thread4") else 2048), 256
                if family == "native":
                    grid = 312 if name in ("grid_312", "stream_64") else 2048
                    require(coverage["kernel"].startswith("gemm_fp16_" + name + "("), name)
                require("gemm" in coverage["kernel"], name)
            require(metrics["launch__grid_size"] == grid and metrics["launch__block_size"] == threads, name)
        rows[name] = row
        print(name, row["uniform"]["ms"], row.get("passed", strategy))
    if main_only:
        require(list(rows) == list(MAINLINE), "incomplete mainline")
    if track in BATCHES and root.resolve() == Path("codex-output/fp16").resolve():
        verify_historical_threshold(plan, {n: json.loads((out / f"{n}.json").read_text())["cases"]
                                for n in rows if "passed" in rows[n]})
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=(*TRACKS, "mainline"))
    parser.add_argument("--out", type=Path, default=Path("codex-output/fp16"))
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    verify(args.track, args.out, args.timing_only)
