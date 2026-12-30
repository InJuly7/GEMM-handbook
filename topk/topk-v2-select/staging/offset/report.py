"""Audit both the default output pitch and the diagnostic stride probes."""

from pathlib import Path
import subprocess
import sys
import shutil
import csv
import gzip
import re
import tempfile
from hashlib import sha256
from statistics import median
import generate

sys.path.insert(0, "../empty")
import audit
from audit import time_data, idle, metric, diff, traces

names = "cq1 g38 g39 g40 cq3 ck5".split()
probes = [n + "p" + str(i) for i in range(3) for n in ["g41", "g42"]]
p = Path("data")
assert len(generate.versions) == 5
for f in ["exit.log", "done.log", "kda/profile.log"]:
    assert (p / f).read_text() == "OK\n"
idle(p / "status.log", 4)
idle(p / "kda/status.log", 10)
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    for sub in ["offset", "empty"]:
        (root / sub).mkdir()
    shutil.copy("../empty/data/timed.cu", root / "empty/timed.cu")
    subprocess.run(
        [sys.executable, "-B", Path("pitch.py").resolve()], cwd=d, check=True
    )
    assert (p / "pitch.cu").read_bytes() == (root / "offset/pitch.cu").read_bytes()
    files = {}
    for file in ["build.sha", "pitch.sha", "kda/config.sha"]:
        for line in (p / file).read_text().splitlines():
            key, name = line.split()
            if name.startswith("/"):
                continue
            assert files.setdefault(name, key) == key
            if name.endswith(".so") or name in [
                "original",
                "timed",
                "offset/pitch",
                "single/boundary",
            ]:
                if len(sys.argv) < 2:
                    continue
                paths = [Path(sys.argv[1]) / name]
            else:
                paths = [
                    root / name,
                    Path("..") / name,
                    Path("../..") / name,
                    Path(name).name,
                    p / Path(name).name,
                ]
            assert any(
                Path(f).is_file() and sha256(Path(f).read_bytes()).hexdigest() == key
                for f in paths
            ), name
for manifest in ["build.sha", "boundary.sha"]:
    for line in (Path("../single/data") / manifest).read_text().splitlines():
        key, n = line.split()
        if n in files:
            assert files[n] == key
assert (p / "check.log").read_text().splitlines() == [
    f"{n} {files[n + '.so']} {pitch} 10616832 ok"
    for n in names + ["g41", "g42"]
    for pitch in ([2048, 2080, 2112] if n in ("g41", "g42") else [2048])
]
with open("isa.csv", "w") as f:
    wr = csv.writer(f)
    wr.writerow(["name", "sgpr", "vgpr", "store_dword", "store_dwordx4", "sha256"])
    for n in ["cq1", *generate.versions]:
        path = Path("../single/data/isa/cq1.s.gz") if n == "cq1" else p / (n + ".s.gz")
        code = gzip.open(path, "rt").read()
        body = re.search(
            r"Begin function \S*topk_ragged_kernel.*?\n(.*?)End function", code, re.S
        )[1]
        meta = [
            x
            for x in code.split(".amdgpu_metadata")[-1].split("  - .args:")[1:]
            if "topk_ragged_kernel" in x
        ]
        assert len(meta) == 1
        sg, vg, private = [
            int(re.search(r"\." + k + r":\s+(\d+)", meta[0])[1])
            for k in ("sgpr_count", "vgpr_count", "private_segment_fixed_size")
        ]
        assert vg == 62 and private == 0
        wr.writerow(
            [
                n,
                sg,
                vg,
                body.count("global_store_dword "),
                body.count("global_store_dwordx4"),
                sha256(body.encode()).hexdigest(),
            ]
        )


def resources(n, count, rows=856):
    repair = {"ck5": "61 18572", "cq3": "33 18568"}.get(n, "34 18568")
    return f"ok ./{n}.so {count} {rows * 2048} resource 62 27392 0 2 resource {repair} 0 2 capacity {min(72, rows)} blocks {rows}"


with open("comparisons.csv", "w") as cf, open("stages.csv", "w") as sf:
    cw = csv.writer(cf)
    sw = csv.writer(sf)
    cw.writerow(
        ["suite", "mode", "base", "test", "forward", "reverse", "mean", "AA", "label"]
    )
    sw.writerow(["suite", "mode", "name", "select_us", "repair_us"])
    for suite, modes in [
        ("edges", "abcdef"),
        ("main", "PWQFCHDJ"),
        ("pitches", "abcdefgh"),
    ]:
        d = p / suite
        probe = suite == "pitches"
        lib = probes if probe else names
        idle(d / "status.log", 1 + 2 * len(modes))
        assert (d / "B.log").read_text().splitlines()[1:] == [
            resources(n, 15, 48) for n in lib
        ]
        print(
            "\n| 输入 | "
            + " | ".join(lib)
            + " | "
            + ("g41p0→g42p0" if probe else "cq1→g38")
            + " 正 / 逆 | 平均 | A/A | 判定 |"
        )
        print("|---|" + "---:|" * 9 + "---|")
        for m in modes:
            count = (
                0
                if probe
                else [72, 73, 850]["abcdef".index(m) % 3]
                if suite == "edges"
                else 0
                if m in "PWQF"
                else 850
                if m in "CH"
                else 856
            )
            v = time_data(d, m, lib, 24, [f"mode {m} rows 856 "], True)
            stages = {n: [] for n in lib}
            for i, order in enumerate(["forward", "reverse"]):
                lines = (d / f"{order}-{m}.log").read_text().splitlines()
                assert lines[1:7] == [resources(n, count) for n in lib[:: 1 - 2 * i]]
                for line in lines[-54:]:
                    _, n, _, a, b = line.split()
                    stages[Path(n).stem].append((float(a), float(b)))
            print(
                f"| [{m}]({d}/forward-{m}.log) | "
                + " | ".join(f"{metric(v, n):.2f}" for n in lib)
                + " | "
                + diff(v, *lib[:2])
                + " |"
            )
            for n in lib:
                assert len(stages[n]) == 18
                sw.writerow([suite, m, n, *map(median, zip(*stages[n]))])
                for b in lib:
                    if b != n:
                        g, avg, aa, label = diff(v, n, b).split(" | ")
                        cw.writerow([suite, m, n, b, *g.split(" / "), avg, aa, label])
with open("counts.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["suite", "mode", "name", "vmem_wr", "valu", "lds", "tcc_miss"])
    for kind, folder, modes, lib in [
        ("pitch", p, "abg", probes),
        ("kda", p / "kda", "PWade", names),
    ]:
        for m in modes:
            log = (folder / m / "pmc.log").read_text()
            assert "HIP_PROF:finish" in log and not re.search(
                "terminated by signal|segmentation fault|error:|\\[error\\]", log, re.I
            )
            rows = list(csv.DictReader((folder / m / "metrics.csv").open()))
            assert len(rows) == 12
            count = {"a": 72, "d": 72, "e": 73}.get(m, 0) if kind == "kda" else 0
            assert [s for s in log.splitlines() if s.startswith("ok ./")] == [
                resources(n, count) for n in lib
            ]
            for i, n in enumerate(lib):
                a, b = rows[2 * i : 2 * i + 2]
                assert (
                    a["gpu-id"] == b["gpu-id"] == "6"
                    and "topk_ragged_kernel" in a["KernelName"]
                    and "topk_repair_kernel" in b["KernelName"]
                )
                w.writerow(
                    [
                        kind,
                        m,
                        n,
                        *[int(a["SQ_INSTS_" + s]) for s in ("VMEM_WR", "VALU", "LDS")],
                        sum(
                            int(val)
                            for key, val in a.items()
                            if key.startswith("TCC_MISS[")
                        ),
                    ]
                )
audit.p = p / "kda"
traces(names, {m: m for m in "PW"}, {})
