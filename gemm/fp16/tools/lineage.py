"""Audit direct deltas in the FP16 performance series and its ablations."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median
import textwrap

from standalone import verify_product, verify_sources
from experiment_metadata import previous_source, validate

LIMIT = Fraction(1, 200)
TRACKS = ("leet", "leet_experiments", "humming", "experiments")
BASE = Path("gemm/fp16")

# Keep measurement IDs stable when changing the reading order or filenames.
PLAN = json.loads((BASE / "tools/coverage.json").read_text())
BATCHES = ("leet", "humming")
INTERMEDIATE = BASE / "experiments/src/intermediate"
# These are the original experimental parents and historical screening groups.
# The current reading order and comparison baselines are exclusively in ROUTE.
HISTORY, CAPTURE, ORIGINAL_BASE = {}, {}, {}
for batch in BATCHES:
    baseline = "-"
    for n, spec in PLAN[batch].items():
        if spec["group"] not in ("mainline", "intermediate"):
            continue
        active = spec["group"] == "mainline"
        HISTORY[n] = (BASE / "mainline" if active else INTERMEDIATE) / spec["file"]
        CAPTURE[n] = spec.get("capture", HISTORY[n].stem)
        ORIGINAL_BASE[n] = baseline
        if active or spec.get("original_group") == "mainline":
            baseline = n

# New edges have their own IDs. Never rewrite a historical parent or measurement.
HISTORICAL_KEPT = {n for t in BATCHES for n, row in PLAN[t].items()
                   if row.get("original_group", row["group"]) == "mainline"}
EXTRA = {"wgmma_wide": INTERMEDIATE / "wgmma_wide.cu"}
FAILED_PREPACK = ("p15_next_a", "m00_base")
ROUTE = json.loads((BASE / "tools/route.json").read_text())
MAINLINE = {n: HISTORY.get(n, BASE / "mainline" / (n + ".cu")) for n in ROUTE}
ROUTE_BASE = {n: row["base"] for n, row in ROUTE.items()}
NEW = MAINLINE.keys() - HISTORY.keys()


def experiment_dir(track):
    group = "controls" if track in BATCHES else "restore"
    return BASE / "experiments/src" / group


def path_for(track, name):
    if name in MAINLINE:
        return MAINLINE[name]
    if name in EXTRA:
        return EXTRA[name]
    if name in HISTORY:
        return HISTORY[name]
    return experiment_dir(track) / (name + ".cu")


def historical_digests(src, track):
    """Recreate only the old metadata, provenance and build comments for archived captures."""
    previous = previous_source(src)
    yield hashlib.sha256(previous).hexdigest()
    lines = previous.decode().split("\n")
    lines[2] = lines[2].replace("// 思路来源: ", "// ", 1)
    if track in ("humming", "experiments"):
        group = "controls" if track == "humming" else "experiments"
        for i in (3, 4):
            lines[i] = lines[i].replace(str(src), f"FP16/humming/{group}/{src.name}")
    yield hashlib.sha256("\n".join(lines).encode()).hexdigest()
    if track == "experiments":
        # The first captures predate the experiments/ subdirectory.
        command = (lines[3] + " " + lines[4][3:]).replace("/experiments/", "/")
        lines[3:5] = textwrap.wrap(command, 150, subsequent_indent="// ", break_on_hyphens=False)
        yield hashlib.sha256("\n".join(lines).encode()).hexdigest()


def verified_digest(src, track, measured):
    if src.parent == experiment_dir(track):
        validate(src, PLAN[track], HISTORY)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != measured and (src.parent != experiment_dir(track) or measured not in historical_digests(src, track)):
        raise ValueError(f"source hash mismatch: {src}")
    return digest


def inventory(track):
    files = {}
    if track in (*BATCHES, "mainline"):
        for folder in (BASE / "mainline", INTERMEDIATE):
            expected = sorted(p for p in (HISTORY | EXTRA | MAINLINE).values() if p.parent == folder)
            if sorted(folder.rglob("*.cu")) != expected:
                raise ValueError(f"source inventory mismatch: {folder}")
        for i, (name, path) in enumerate(HISTORY.items(), 1):
            spec = next(PLAN[t][name] for t in BATCHES if name in PLAN[t])
            fields = path.read_text().splitlines()[1][3:].split(" | ")
            if not CAPTURE[name].startswith(f"{i:02d}_") or fields[:3] != [name, spec["parent"], spec["strategy"]]:
                raise ValueError(f"number, ID or direct source mismatch: {path}")
        if track == "mainline":
            from audit_route import verify_route
            verify_route()
            return MAINLINE.copy()
        files.update((n, p) for n, p in HISTORY.items() if n in PLAN[track])
    # Both measurement batches share a directory. Check the whole directory
    # before selecting this batch so stray or missing sources still fail.
    directory = experiment_dir(track)
    expected = {n for t in TRACKS if experiment_dir(t) == directory for n in PLAN[t] if n not in HISTORY}
    sources = {src.stem: src for src in sorted(directory.glob("*.cu"))}
    if sources.keys() != expected:
        raise ValueError(f"{directory} inventory mismatch: {sources.keys() ^ expected}")
    for n, src in sources.items():
        if n in PLAN[track]:
            validate(src, PLAN[track], HISTORY)
            files[n] = src
    return files


def savings(case):
    """Keep signed ratios exact through both medians and the paired mean."""
    def middle(samples):
        return median(Fraction(str(x)) for x in samples)
    if len(case["rounds"]) != 2:
        raise ValueError("expected one forward and one reverse round")
    return [1 - middle(r["child_us"]) / middle(r["parent_us"]) for r in case["rounds"]]


def _ablation(plan, edges, control, parent):
    cases = edges.get(control, {})
    spec = plan.get(control, {})
    return (spec.get("parent") == parent and spec.get("group") == "controls"
            and set(cases) == {"integer", "uniform"}
            and all(max(savings(c)) < -max(LIMIT, c["noise"]) for c in cases.values()))


def _dependency(name, plan):
    """Require the actual consumer and the constraint that prevents removing its prerequisite."""
    if name == "p13_slots" and plan.get("p14_pingpong", {}).get("parent") == name:
        code = path_for("leet", "p14_pingpong").read_text()
        # A single slot would let the next copy overwrite the tile still in use.
        return (plan["p14_pingpong"]["group"] == "intermediate" and "constexpr int STAGES = 2;" in code
                and "load_tile(i * 32, i % STAGES);\n        compute_tile((i + 1) % STAGES);" in code)
    if name not in ("m02_ring", "m05_cta") or plan.get("m07_ss", {}).get("group") != "mainline":
        return False
    consumer = path_for("humming", "m07_ss").read_text()
    if "static_assert(Stages >= 3 && (BN / WN) % 4 == 0," not in consumer:
        return False
    if name == "m02_ring":
        return "Stages = 3," in consumer
    return "BN = 256, WN = 64" in consumer and "BN = 128," in path_for("humming", "m04_persistent").read_text()


def verify_historical_threshold(plan, edges):
    """Reproduce the former +0.5% rule only for the original 25-version capture."""
    controls = {
        "p09_ld_b": [("q05_no_ld_b", "p12_async_a"), ("q11_scalar_b", "p15_next_a")],
        "p14_pingpong": [("q06_no_overlap", "p15_next_a")],
        "m04_persistent": [("c01_no_grid", "m07_ss")],
    }
    for n, spec in plan.items():
        if spec["group"] not in ("mainline", "intermediate") or spec.get("parent") == "-":
            continue
        if n not in edges or "uniform" not in edges[n]:
            raise ValueError(f"{n} has no paired target measurements")
        gain = mean(savings(edges[n]["uniform"]))
        if gain > LIMIT:
            cases = edges[n]
            if set(cases) != {"integer", "uniform"} or any(min(savings(c)) <= c["noise"] for c in cases.values()):
                raise ValueError(f"{n} needs stable paired measurements before promotion")
            continue
        if n in controls and all(_ablation(plan, edges, *pair) for pair in controls[n]):
            continue
        if _dependency(n, plan):
            continue
        raise ValueError(f"{n}: {float(gain):+.6%} does not exceed +0.5% and lacks verified synergy or dependency")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="List sources in measurement order")
    parser.add_argument("track", choices=(*TRACKS, "mainline"))
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    selected = inventory("mainline" if args.main_only else args.track)
    for name, src in selected.items():
        if args.main_only and ROUTE[name]["batch"] != args.track:
            continue
        if not args.main_only or name in MAINLINE:
            if src.read_text().splitlines()[1].split()[1] != name:
                raise ValueError(f"unexpected measurement ID in {src}")
            print(src)
