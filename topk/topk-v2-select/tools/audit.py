"""Offline checks. Pass --bin /path/to/bin to verify saved .so and benchmark files as well."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re

from report import batches, edges
from results import ROOT, load_ok, sources, write


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def files(bin_dir, all_batches):
    libraries = {}
    for batch, (_, names) in batches.items():
        folder = ROOT / batch
        if not folder.is_dir() and not all_batches:
            continue
        env = (folder / "env.log").read_text()
        bench = re.findall(r"^(\w{64})  bench$", env, re.M)[-1]
        driver = {
            "seventh": "tools/probe.cu",
            "eighth": "tools/probe.cu",
            "ninth": "tools/stress.cu",
            "control": "tools/short.cu",
            "layout": "tools/short.cu",
            "register": "tools/short.cu",
            "combined": "tools/short.cu",
            "keys": "tools/short.cu",
            "masks": "tools/short.cu",
            "confirm": "tools/short.cu",
        }.get(batch, "src/q09.cu")
        assert digest(Path(driver)) + "  " + driver in env
        group = "initial" if batch in ("first", "second") else batch
        if bin_dir:
            assert digest(bin_dir / group / "bench") == bench, batch
        assert {f.stem for f in folder.glob("*.sha")} == set(names.split())
        for n in names.split():
            lines = (folder / (n + ".sha")).read_text().splitlines()
            assert lines[0] == digest(sources[n]) + "  src/" + n + ".cu"
            lib = lines[1].split()[0]
            assert lib == libraries.setdefault(n, lib)
            if bin_dir:
                assert digest(bin_dir / group / (n + ".so")) == lib
            if batch not in ("first", "second"):
                assert (
                    n + ".so " + lib + " ok 143 143 24 24"
                    in (folder / "independent.log").read_text()
                )
    print("distinct libraries", len(libraries))
    return libraries


def audit(libraries, bin_dir=None):
    group = ROOT / "audit"
    for line in (group / "scripts.sha").read_text().splitlines():
        want, path = line.split()
        assert digest(Path(path)) == want, path
    late = {f"s{i}" for i in range(39, 67)}
    for name in ("independent", "refined"):
        for folder, versions in [
            (group, libraries.keys() - late),
            (ROOT / "layout", set(batches["layout"][1].split())),
            (ROOT / "register", set(batches["register"][1].split())),
            (ROOT / "combined", set(batches["combined"][1].split())),
            (ROOT / "keys", set(batches["keys"][1].split())),
            (ROOT / "masks", set(batches["masks"][1].split())),
            (ROOT / "confirm", set(batches["confirm"][1].split())),
        ]:
            lines = (folder / (name + ".log")).read_text().splitlines()
            assert len(lines) == 2 + len(versions)
            for n in versions:
                assert any(
                    line.startswith(n + ".so " + libraries[n] + " ok ")
                    for line in lines[2:]
                )
        print(name, lines[1])
    for batch in ("masks", "confirm"):
        folder = ROOT / batch
        assert digest(Path("tools/mask_inputs.py")) in (folder / "env.log").read_text()
        mask_lines = (folder / "mask.log").read_text().splitlines()
        assert mask_lines[1] == "rows [737, 737, 1, 1] indices per library 3022848"
        for n in batches[batch][1].split():
            assert n + ".so " + libraries[n] + " ok 148 148 0 0" in mask_lines
        print(batch, mask_lines[1])
    individual = (group / "standalone.log").read_text().splitlines()
    individual += (ROOT / "layout/standalone.log").read_text().splitlines()
    individual += (ROOT / "register/standalone.log").read_text().splitlines()
    individual += (ROOT / "combined/standalone.log").read_text().splitlines()
    individual += (ROOT / "keys/standalone.log").read_text().splitlines()
    individual += (ROOT / "masks/standalone.log").read_text().splitlines()
    individual += (ROOT / "confirm/standalone.log").read_text().splitlines()
    if bin_dir:
        executables = {
            p.parent.name: digest(p)
            for p in (bin_dir.parent / "binaries").rglob("test")
        }
        for row in individual:
            _, source, exe, *_ = row.split()
            assert executables[source] == exe
    assert len(individual) == len(libraries)
    for n in libraries:
        assert any(
            line.startswith("src/" + n + ".cu " + digest(sources[n]) + " ")
            and line.endswith(" B+C ok")
            for line in individual
        )
    for line in (group / "bounds.sha").read_text().splitlines()[:2]:
        want, path = line.split()
        assert digest(Path(path)) == want
    bins = (0x7C0 - 0x041) + (0xFBF - 0x841)
    assert (
        group / "bounds.log"
    ).read_text().strip() == f"bins {bins} probes {bins * 512} mismatches 0"
    print("standalone", len(individual), "boundary probes", bins * 512)


def waits(libraries):
    root = ROOT / "waits"
    lines = (root / "env.log").read_text().splitlines()
    assert lines[1] in (ROOT / "first/env.log").read_text()
    names = ["q09"] + sorted(edges) + ["r22"]
    assert len(lines) == len(names) + 2
    for n, line in zip(names, lines[2:]):
        assert line == libraries[n] + "  ./" + n + ".so"
    out = {}
    for mode in ["math", "waits"]:
        folder = root / mode
        info = load_ok((folder / "run.log").read_text(), "C")
        assert list(info) == names
        with (folder / "out.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * len(names)
        for i, r in enumerate(rows):
            n = names[i // 2]
            k = i % 2
            stage = ("ragged", "repair")[k]
            assert (
                int(r["Index"]) == i and "topk_" + stage + "_kernel" in r["KernelName"]
            )
            assert r["gpu-id"] == "8" and r["wgr"] == "1024" and r["wave_size"] == "64"
            assert int(r["lds"]) == 512 * ((info[n]["lds"][k] + 511) // 512)
            assert (
                int(r["grd"]) == info[n]["grid"][k] * 1024
                and int(r["SQ_WAVES"]) == info[n]["grid"][k] * 16
            )
            out.setdefault((n, k), dict(version=n, stage=stage)).update(
                {key: int(v) for key, v in r.items() if key.startswith("SQ_")}
            )
    # The two counter families are measured separately. A disagreement
    # on the same deterministically executed kernel indicates a bad capture.
    with (ROOT / "counters.csv").open() as f:
        for r in csv.DictReader(f):
            if r["mode"] == "C" and r["version"] in names:
                k = 0 if r["stage"] == "ragged" else 1
                rec = out[r["version"], k]
                for event in ("SQ_INSTS_VALU", "SQ_INSTS_VMEM_WR"):
                    assert int(r[event]) == rec[event], (
                        r["version"],
                        event,
                        r[event],
                        rec[event],
                    )
    write("waits.csv", list(out.values()))
    print("rocprof launches", len(out) * 2)


def reused(libraries):
    d = ROOT / "reused"
    assert re.search(
        r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%", (d / "status.log").read_text(), re.M
    )
    for line in (d / "scripts.sha").read_text().splitlines():
        sha, path = line.split()
        assert digest(Path(path)) == sha
    lines = (d / "result.log").read_text().splitlines()
    assert (
        lines[1]
        == "counts 0 73 72 1 71 160 128 0 cycles 12 indices per library 31457280"
    )
    variants = batches["confirm"][1].split()
    assert len(lines) == len(variants) + 2
    for n in variants:
        capacity = 160 if n == "r22" else 72
        assert f"{n}.so {libraries[n]} ok {capacity}" in lines
    print("reused", len(variants), "libraries", lines[1])


def traces():
    import critical

    for mode in "CIORT":
        failed = (ROOT / "rejected-hipprof" / (mode + ".log")).read_text()
        assert "terminated by signal: 11" in failed
        try:
            load_ok(failed, mode)
        except ValueError as exc:
            assert "profiler or process failure" in str(exc)
        else:
            raise AssertionError("Bad trace accepted")
    critical.verify()
    with (ROOT / "single.csv").open() as f:
        isolated = list(csv.DictReader(f))
    assert [
        {k: str(v) for k, v in row.items()} for row in critical.single()
    ] == isolated
    print("isolated timestamp pairs", sum(int(r["pairs"]) for r in isolated))
    with (ROOT / "critical.csv").open() as f:
        reported = list(csv.DictReader(f))
    computed = [
        {k: str(v) for k, v in row.items()}
        for m in "CIORT"
        for row in critical.analyze(m)
    ]
    assert computed == reported
    print(
        "rejected hipprof logs 5, valid rocprof timestamp pairs",
        sum(int(r["pairs"]) for r in reported),
    )


def validate_docs():
    links = 0
    for path in [Path("README.md"), Path("STATUS.md"), *Path("reports").glob("*.md")]:
        for url in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" not in url:
                assert (path.parent / url.split("#")[0]).exists(), (path, url)
                links += 1
    print("links", links)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    libs = files(args.bin, not args.partial)
    if not args.partial:
        assert (
            set(edges)
            == {f.stem for f in Path("reports").glob("s*.md")}
            == set(libs) - {"q09", "r22"}
        )
        audit(libs, args.bin)
        waits(libs)
        reused(libs)
        traces()
    validate_docs()
