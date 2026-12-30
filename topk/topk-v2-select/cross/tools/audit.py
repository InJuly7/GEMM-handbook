"""Offline audit of per-source tests, negative controls, batch logs and links."""

from pathlib import Path
import re
import subprocess
import sys
import csv
import argparse
from hashlib import sha256

from report import (
    addons,
    imported,
    ay3_variants,
    combo,
    schedule,
    edges,
    rejected,
    extended,
    joint_sources,
)
from results import ROOT, sources


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_subset(root, libs, archive, replay):
    scripts = (root / "scripts.sha").read_text().splitlines()
    assert len(scripts) == 6
    for line in scripts:
        key, name = line.split()
        path = Path(name)
        if not path.exists():
            path = Path("..") / path
        assert key == digest(path)
    assert len(
        re.findall(
            r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
            (root / "status.log").read_text(),
            re.M,
        )
    ) >= (4 if root.name == "audit" else 3)
    standalone = (root / "standalone.log").read_text().splitlines()
    assert len(standalone) == len(libs)
    for n in libs:
        source = digest(sources[n])
        (line,) = [
            entry for entry in standalone if entry.startswith(f"src/{n}.cu {source} ")
        ]
        assert line.endswith(" B+C ok")
        if archive:
            folder = archive / "individual" / source
            assert digest(folder / "test") == line.split()[2]
            assert digest(folder / (n + ".cu")) == source
            assert " 98304 " in (folder / "boundary.log").read_text()
            t = (folder / "target.log").read_text()
            assert (
                " 1753088 " in t
                and t.count("stage self ") == 9
                and t.count("time self ") == 2
            )
    for name, total in [("audit_inputs", 1216512), ("frontier", 737 * 2 * 2048)]:
        data = (root / (name + ".log")).read_text().splitlines()
        assert len(data) == 2 + len(libs.keys() - rejected)
        assert "pci_bus_id=192," in data[0]
        assert data[1].endswith(f"indices per library {total}"), data[1]
        expected = None
        for n in libs.keys() - rejected:
            prefix = f"{n}.so {libs[n]} ok "
            (row,) = [entry for entry in data[2:] if entry.startswith(prefix)]
            counts = list(map(int, row[len(prefix) :].split()))
            if expected is None:
                expected = counts
            assert (
                len(counts) == 4
                and counts == expected
                and counts[0] == counts[1]
                and counts[2] == counts[3]
            )
        print(name, data[1], expected)
    reuse = (root / "reuse.log").read_text().splitlines()
    assert (
        "pci_bus_id=192," in reuse[0]
        and reuse[1]
        == "counts 0 73 72 1 71 160 128 0 cycles 12 indices per library 31457280"
    )
    assert reuse[2:] == [n + ".so " + libs[n] + " ok 72" for n in replay]
    print("reuse", len(reuse) - 2, reuse[1])


def audit(archive):
    root = ROOT / "audit"
    libs = {}
    for batch, (modes, group) in schedule.items():
        folder = ROOT / batch
        assert set(p.stem for p in folder.glob("*.sha")) == set(group.split())
        for n in group.split():
            rows = (folder / (n + ".sha")).read_text().splitlines()
            assert rows[0] == f"{digest(sources[n])}  src/{n}.cu"
            key = rows[1].split()[0]
            assert libs.setdefault(n, key) == key
            if archive:
                assert digest(archive / batch / (n + ".so")) == key
        for mode in modes:
            for order in ("forward", "reverse"):
                clock = folder / f"{order}-{mode}.clock"
                assert clock.stat().st_size > 0 and "sclk clock" in clock.read_text()
    assert (
        set(libs)
        == set(sources)
        == set(edges) | set(joint_sources) | {"q09", "s66", "u3", "ak2"}
    )
    for n in ("q09", "s66"):
        assert digest(sources[n]) == digest(Path("../src") / f"{n}.cu")
    assert digest(Path("tools/test.sh")) == digest(Path("../tools/test.sh"))
    for f in Path("patches").glob("*.diff"):
        p, n = f.stem.split("-")
        diff = subprocess.run(
            ["patch", "--silent", "-o", "-", str(sources[p]), str(f)],
            check=True,
            capture_output=True,
        ).stdout
        # The two metadata lines identifying the new version are outside the diff.
        assert diff.splitlines()[3:] == sources[n].read_bytes().splitlines()[3:], f
    extra = [f"b{i}" for i in range(37, 43)]
    verify_subset(
        root,
        {
            n: h
            for n, h in libs.items()
            if n not in extra
            and n not in extended
            and n not in ay3_variants + imported + addons["fusion"] + addons["wave"]
        },
        archive,
        schedule["confirm"][1].split(),
    )
    verify_subset(ROOT / "extra", {n: libs[n] for n in extra}, archive, extra)
    verify_subset(ROOT / "extended", {n: libs[n] for n in extended}, archive, extended)
    verify_subset(ROOT / "combo_checks", {n: libs[n] for n in combo}, archive, combo)
    extra_tests = [(b + "_checks", subset) for b, subset in addons.items()]
    for folder, subset in extra_tests:
        verify_subset(ROOT / folder, {n: libs[n] for n in subset}, archive, subset)
    for folder, subset in [
        ("extended", extended),
        ("combo_checks", combo),
    ] + extra_tests:
        key, script = (ROOT / folder / "window.sha").read_text().split()
        assert digest(Path(script)) == key
        rows = (ROOT / folder / "window.log").read_text().splitlines()
        assert len(rows) == len(subset) + 2 and "pci_bus_id=192," in rows[0]
        assert rows[1] == "rows [140, 140, 280, 280] indices per library 1720320", rows[
            1
        ]
        for n in subset:
            assert any(row.startswith(n + ".so " + libs[n] + " ok ") for row in rows)
        assert len({row.split(" ok ")[1] for row in rows[2:]}) == 1
        print("short and window", rows[1])
    gate = ROOT / "gate_checks"
    key, script = (gate / "gate_inputs.sha").read_text().split()
    assert digest(Path(script)) == key
    rows = (gate / "gate_inputs.log").read_text().splitlines()
    assert len(rows) == 6 and "pci_bus_id=192," in rows[0]
    assert rows[1] == "rows [1, 1, 64, 64] indices per library 266240"
    assert rows[2:] == [
        f"{n}.so {libs[n]} ok 1 1 48 48" for n in ["bg1", "bf2", "bd2", "ay3"]
    ]
    print("262144 gate", rows[1])
    print(len(libs), "standalone B+C,", len(edges), "selection variants")
    negative = (root / "reject.log").read_text().splitlines()
    controls = {"ak2", "b02"} | {f"b{i}" for i in range(16, 32)}
    assert len(negative) == len(controls)
    for n in controls:
        prefix = f"{n}.so {libs[n]} "
        (line,) = [entry for entry in negative if entry.startswith(prefix)]
        assert (
            "row " in line and ", slot" in line
            if n in rejected
            else line == prefix + "ok"
        ), line
    print(len(rejected), "negative controls reproduced")
    assert (
        subprocess.check_output([sys.executable, "-B", "tools/invariants.py"])
        == (ROOT / "invariants.log").read_bytes()
    )
    for line in (root / "post.sha").read_text().splitlines():
        key, name = line.split()
        assert key == digest(Path(name))
    with (ROOT / "compare.csv").open() as f:
        pairs = list(csv.DictReader(f))
    for n, info in edges.items():
        assert any(
            r["parent"] == info["parent"] and r["child"] == n and r["mode"] == "C"
            for r in pairs
        )
    assert all(r["passed"] == "False" for r in pairs if r["child"] in rejected)
    print("mode comparisons", len(pairs))
    count = 0
    for doc in [Path("README.md"), *Path("reports").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if not link.startswith("https://"):
                assert (doc.parent / link.split("#")[0]).exists(), (doc, link)
                count += 1
    print("links", count)


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path)
    audit(parser.parse_args().bin)
