"""Require an auditable record of every tested program and every timed stage."""

import csv
from pathlib import Path
from hashlib import sha256

from report import (
    addons,
    imported,
    ay3_variants,
    combo,
    schedule,
    joint_sources,
    edges,
    rejected,
    extended,
)
from results import ROOT, sources, write


def rows(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    assert __debug__
    times = rows("times")
    counters = rows("counters")
    expected = {
        (b, m, n)
        for b, (modes, names) in schedule.items()
        for m in modes
        for n in names.split()
    }
    assert len(times) == len(expected)
    assert {(r["batch"], r["mode"], r["version"]) for r in times} == expected
    assert len(counters) == 2 * len(expected)
    assert {(r["batch"], r["mode"], r["version"], r["stage"]) for r in counters} == {
        (*x, k) for x in expected for k in ("ragged", "repair")
    }
    asm = {(r["version"], r["stage"]): r for r in rows("isa")}
    assert len(asm) == 2 * len(sources)
    clocks = (
        rows("critical")
        + rows("all_c")
        + rows("extended_critical")
        + rows("combo_critical")
        + rows("prefix_critical")
        + [r for b in addons for r in rows(b + "_critical")]
    )
    assert all(int(r["pairs"]) == 24 for r in clocks)
    clean = rows("timestamp_sensitivity")
    assert len(clean) == len(clocks)
    assert sum(int(r["retained"]) for r in clean) == sum(
        int(r["pairs"]) for r in clocks
    ) - sum(r["measured"] == "True" for r in rows("timestamp_overlaps"))
    clean_c = {
        (r["batch"], r["tag"], r["version"]): r for r in clean if r["mode"] == "C"
    }
    for group, tag in (
        ("all_c", "forward"),
        ("all_c", "reverse"),
        ("short_trace", "C"),
        ("trace", "C"),
    ):
        assert float(clean_c[group, tag, "b32"]["clean_span_us"]) < float(
            clean_c[group, tag, "ak2"]["clean_span_us"]
        )
    index = []
    for n in sorted(sources):
        path = sources[n]
        body = path.read_text()
        h = sha256(path.read_bytes()).hexdigest()
        samples = [r for r in times if r["version"] == n]
        windows = [r for r in clocks if r["version"] == n]
        assert any(r["mode"] == "C" for r in windows)
        if n in extended:
            assert {
                r["mode"] for r in rows("extended_critical") if r["version"] == n
            } == set("CAORTHDJIX")
        if n in combo:
            assert {
                r["mode"] for r in rows("combo_critical") if r["version"] == n
            } == set("CAORTHDJIXF")
        if n in schedule["prefix"][1].split():
            assert {
                r["mode"] for r in rows("prefix_critical") if r["version"] == n
            } == set("WPQ")
        for b in addons:
            if n in schedule[b][1].split():
                assert {
                    r["mode"] for r in rows(b + "_critical") if r["version"] == n
                } == set(schedule[b][0])
        if n == "bj2" or n in addons["wave"]:
            ref = "bh0" if n == "bj2" else "bn1"
            base = sources[ref].read_text()
            assert (
                body[body.index("struct TopKRegister :") :]
                == base[base.index("struct TopKRegister :") :]
            )
            assert asm[n, "ragged"]["signature"] == asm[ref, "ragged"]["signature"]
        if n in edges or n in imported or n == "bn1":
            ref = (
                "bj2"
                if n in ("bn1", "e01")
                else "ay3"
                if n in ay3_variants + imported
                else "ak2"
            )
            base = sources[ref].read_text()
            # Check the entire repair implementation, the launch interface, and the driver.
            assert (
                body.split("struct TopKRegister :", 1)[0].splitlines()[3:]
                == base.split("struct TopKRegister :", 1)[0].splitlines()[3:]
            )
            assert (
                body[body.index("TOPK_KERNEL void topk_repair_kernel") :]
                == base[base.index("TOPK_KERNEL void topk_repair_kernel") :]
            )
            assert asm[n, "repair"]["signature"] == asm[ref, "repair"]["signature"]
            parent = edges[n]["parent"] if n in edges else ref
            assert (Path("patches") / (parent + "-" + n + ".diff")).is_file()
        groups = list(dict.fromkeys(x["batch"] for x in samples))
        assert groups
        first = ROOT / groups[0]
        sha = (first / (n + ".sha")).read_text().splitlines()
        assert sha[0].split()[0] == h
        for b in groups:
            assert (ROOT / b / (n + ".build")).is_file()
            assert (ROOT / b / (n + ".s.gz")).is_file()
        index.append(
            dict(
                version=n,
                kind="rejected"
                if n in rejected
                else "repair_control"
                if n in ("f01", "f02", "f03")
                else "selection_bj2"
                if n == "e01"
                else "external_bj2"
                if n == "bn1"
                else "external_ay3"
                if n in imported
                else "independent_repair"
                if n in joint_sources
                else "selection_ay3"
                if n in ay3_variants
                else "selection"
                if n in edges
                else "reference",
                parent=edges.get(n, {}).get(
                    "parent",
                    {
                        "bn1": "bj2",
                        "bj2": "bh0",
                        "bn4": "bn1",
                        "f01": "bn1",
                        "f02": "f01",
                        "f03": "f02",
                    }.get(n, ""),
                ),
                source_sha=h,
                lib_sha=sha[1].split()[0],
                repair_asm=asm[n, "repair"]["signature"],
                batches=" ".join(groups),
                mode_batches=len(samples),
                hip_event_rounds=26 * len(samples),
                pmc_kernels=6 * len(samples),
                timestamp_pairs=sum(int(x["pairs"]) for x in windows),
            )
        )
    write("coverage.csv", index)
    print(
        len(index),
        "sources",
        len(edges),
        "selection-only",
        len(expected),
        "batch-mode-library records",
        len(clocks) * 24,
        "timestamp pairs",
    )
    for step in ("ak2", "b32"):
        assert {
            x["mode"] for x in times if x["version"] == step and x["batch"] == "confirm"
        } == set("CIXDJFUZHLRATOSMPNYKQVW")
    c = [
        r
        for r in rows("compare")
        if r["mode"] == "C" and r["parent"] == "ak2" and r["child"] == "b32"
    ]
    assert {"confirm", "reserve", "focused", "shortcut"} <= {r["batch"] for r in c}
    for r in c:
        assert (
            min(float(r["forward"]), float(r["reverse"])) > float(r["noise"])
            and float(r["mean"]) > 0.005
            and r["passed"] == "True"
        ), r
    print("ak2 to b32 independent C passes", len(c))
    print("timestamps excluding raw overlaps", sum(int(r["retained"]) for r in clean))


if __name__ == "__main__":
    main()
