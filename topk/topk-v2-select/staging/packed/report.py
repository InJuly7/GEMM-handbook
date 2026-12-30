"""Audit immutable records, event rotation, KDA traces and output alignments."""

import sys
import gzip
import csv
import re
import tempfile
import subprocess
from pathlib import Path
from statistics import median
from hashlib import sha256


sys.path.insert(0, "../../sparse/tools")
sys.path.insert(
    0, "../../../../third-party/kda/engine/skills/engine-profiling/tools/steady"
)
from paired import idle, time_data, metric, diff
from crit_path import attribute

series = Path.cwd().name
pair = series == "pair"
generic = series == "generic"
wide = series == "wide"
ahead = series == "ahead"
derivative = series != "packed"
names, target = {
    "packed": ("bs3 bz4 g12 bz2", "bz4"),
    "hot": ("bs3 g18 bz4 g19", "g18"),
    "wide": ("bs3 ca5 g20 bv0", "g20"),
    "pair": ("g20 g21 g22 g23", "g22"),
    "generic": ("bs3 cc3 ca5 g24", "cc3"),
    "wave": ("cc3 g25 g26 g27", "g26"),
    "gate4": ("cc3 g26 g28 g29", "g28"),
    "four": ("cc3 g26 g30 g31", "g31"),
    "probe55": ("cc3 g28 g32 g33", "g32"),
    "ahead": ("bs3 cc3 ci0 g24", "ci0"),
}[series]
names = names.split()
standard, mixed, profile, align_modes, shifts = {
    "packed": ("CHDJ", "abcdefghilm", "CHabeflm", "aefhlm", 2),
    "hot": ("CHDJL", "abcdefguvwxlm", "CHabefwx", "aefhlmuvwx", 2),
    "wide": ("CHDJL", "abcdefguvwxlm", "CHabefwx", "aefhlmuvwx", 4),
    "pair": ("CH", "abefpqrstyzw", "CHaeprtz", "pqrstyz", 2),
    "generic": ("DJCHLFZ", "abeflm", "CHDJabfm", "eflm", 4),
    "ahead": ("DJCHLFZUXI", "abeflm", "CHDJabfm", "eflm", 4),
    "probe55": ("CHDJLFZ", "abeflmpqrstwx", "CHabefrs", "aeflmpqrtw", 2),
    "four": ("CHDJZ", "abefpqrstwx", "CHapqrsw", "aefpqrst", 4),
    "gate4": ("CHDJLFZ", "abeflmpqrtwxyz", "CHDJatyz", "eflmpqtz", 4),
    "wave": ("CHDJLFZ", "abeflmpqrtwx", "CHDJaqtw", "aeflmpqrtw", 2),
}[series]
labels = dict(
    zip(
        "CHJDabcdefghilm",
        "C H J D 交错 随机 升序 降序 临界 不足 倒放 低填交错 低填随机 低填临界 低填不足".split(),
    )
)
labels.update(dict(zip("Luvwx", "L 散填交错 散填随机 散填临界 散填不足".split())))
labels.update(
    dict(
        zip(
            "FZpqrstyz",
            "F Z 同字临界 同字混合 异字临界 异字混合 半数临界 半数混合 少数临界".split(),
        )
    )
)
labels.update({m: m for m in "UXI"})
r = Path("data" if derivative else "results")
p = r if derivative else Path("extra")
orig = Path("../packed/results") if derivative else r
assert (r / "exit.log").read_text() == "OK\n"
if not derivative:
    idle(r / "status.log", 2)
idle(r / "standard/status.log", 2 * len(standard) + 1)
idle(r / "mixed/status.log", 2 * len(mixed) + 1)
if not derivative or wide or ahead:
    idle(p / "retest/status.log", 5)
files = {}


def manifest(path, temp=None):
    for line in path.read_text().splitlines():
        key, name = line.split()
        p = Path(name)
        if p.is_absolute():
            continue
        binary = p.suffix == ".so" or name in ("standard", "custom", "original", "solo")
        assert files.setdefault(name, key) == key
        if binary:
            if len(sys.argv) == 1:
                continue
            choices = [Path(sys.argv[1]) / name]
        elif name.endswith(".bin"):
            choices = [temp / name]
        else:
            choices = [
                Path(root) / name
                for root in (
                    ".",
                    "..",
                    "../order",
                    "results",
                    "../..",
                    "../../cross",
                    "../../sparse",
                )
            ] + [Path("..") / p.name]
            if derivative:
                if name.startswith(series + "/") or name.startswith(
                    "staging/" + series + "/"
                ):
                    choices = [r / p.name] if p.name == "align.py" else [Path(p.name)]
                else:
                    choices += [Path("../packed") / name, orig / p.name]
        assert any(
            x.is_file() and sha256(x.read_bytes()).hexdigest() == key for x in choices
        ), name


with tempfile.TemporaryDirectory() as td:
    md = subprocess.check_output(
        [sys.executable, "-B", Path("../order/inputs.py").resolve()], cwd=td
    )
    assert md == (orig / "records.txt").read_bytes()
    assert md == Path("../order/results/records.txt").read_bytes()
    assert (
        subprocess.check_output(
            [sys.executable, "-B", (orig / "lower.py").resolve()], cwd=td
        )
        == (orig / "lower.txt").read_bytes()
    )
    if derivative:
        assert (
            subprocess.check_output(
                [sys.executable, "-B", Path("../hot/spread.py").resolve()], cwd=td
            )
            == Path("../hot/data/spread.txt").read_bytes()
        )
        if pair or series in ("wave", "gate4", "four", "probe55"):
            subprocess.run(
                [sys.executable, "-B", Path("../pair/inputs.py").resolve()],
                cwd=td,
                check=True,
            )
            assert (Path(td) / "pairs.csv").read_bytes() == (
                Path("../pair/data/pairs.csv")
            ).read_bytes()
        if series == "hot":
            sys.path.insert(0, ".")
            from model import estimate

            estimate(Path(td))
        # Anchor regenerated records and unchanged binaries to the first audit.
        for line in (orig / "build.sha").read_text().splitlines():
            key, name = line.split()
            if name.endswith(".bin") or name in (
                "standard",
                "custom",
                "original",
                "bs3.so",
                "bz4.so",
            ):
                files[name] = key
    manifest(r / "build.sha", Path(td))
    if series in ("wave", "gate4", "four", "probe55"):
        prior = {
            name: key
            for key, name in (
                line.split()
                for line in Path("../generic/data/build.sha").read_text().splitlines()
            )
        }
        for name in ("cc3.so", "standard", "original", "custom", "solo"):
            assert prior[name] == files[name], name
    if ahead:
        old = {
            name: key
            for key, name in (
                line.split()
                for line in Path("../generic/data/build.sha").read_text().splitlines()
            )
        }
        for name in (
            "bs3.so",
            "cc3.so",
            "g24.so",
            "standard",
            "custom",
            "solo",
            "original",
        ):
            assert old[name] == files[name], name
        # Verify the three reads are the sole device change from cc3.
        before = Path("../src/cc3.cu").read_text().splitlines()[3:]
        after = Path("../src/ci0.cu").read_text().splitlines()[3:]
        line = next(i for i, (x, y) in enumerate(zip(before, after)) if x != y)
        assert after[line : line + 3] == [
            "    }",
            "#pragma unroll",
            "    for (uint32_t s=0;s<stripes;++s) {",
        ]
        assert after[:line] + after[line + 3 :] == before
    if series == "probe55":
        old = {
            name: key
            for key, name in (
                line.split()
                for line in Path("../gate4/data/build.sha").read_text().splitlines()
            )
        }
        assert old["g28.so"] == files["g28.so"]
        sys.path.insert(0, ".")
        from predict import run
        from indistinguishable import analyze

        analyze(Path(td))

        run(Path(td))
    if series == "wave":
        sys.path.insert(0, ".")
        from model import run

        run(Path(td))
    if series in ("gate4", "four"):
        wide_keys = {
            name: key
            for key, name in (
                line.split()
                for line in Path("../wave/data/build.sha").read_text().splitlines()
            )
        }
        assert wide_keys["g26.so"] == files["g26.so"]
    if series in ("generic", "pair"):
        prior = dict(
            (name, key)
            for key, name in (
                line.split()
                for line in Path("../wide/data/build.sha").read_text().splitlines()
            )
        )
        for name in (
            "standard",
            "custom",
            "original",
            "solo",
            "ca5.so" if generic else "g20.so",
        ):
            assert prior[name] == files[name], name
    if derivative:
        for name, key in files.items():
            if name.endswith(".bin"):
                assert sha256((Path(td) / name).read_bytes()).hexdigest() == key

manifest(p / "config.sha")
for test, size, tail in [
    ("window", 1720320, "75 75 280 280"),
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    log = (r / f"{test}.log").read_text().splitlines()
    assert "pci_bus_id=192" in log[0] and log[1].endswith(f"indices per library {size}")
    assert log[2:] == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names]
alog = (p / "align.log").read_text().splitlines()
assert len(alog) == 4 * shifts * len(align_modes)
for line, (m, n, j) in zip(
    alog, ((m, n, j) for m in align_modes for n in names for j in range(shifts))
):
    assert line.startswith(f"{m} {n} {j} 884736 ")
    assert list(map(int, line.split()[-2:])) == (
        [8196, 8196] if m not in "hlm" else [10232 if m == "h" else 10240, 10244]
    )
print(
    "| 输入 | "
    + " | ".join(names)
    + f" | {names[0]}→{target} 正 / 逆 | 均值 | A/A | 判定 |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
with open("comparisons.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "case",
            "from",
            "to",
            "base_us",
            "child_us",
            "forward",
            "reverse",
            "mean",
            "AA",
            "result",
        ]
    )
    modes = standard + mixed
    if wide or ahead or not derivative:
        modes += "HC"
    for num, m in enumerate(modes):
        retest = (not derivative or wide or ahead) and num >= len(modes) - 2
        dest = p / "retest" if retest else r / ("standard" if m.isupper() else "mixed")
        rows = 144 if m == "L" else 856 if m.isupper() else 432
        count = 850 if m in "CHZ" else 0 if m in "FU" else rows
        seq = (
            (
                "ci0 bs3 g24 cc3"
                if ahead
                else "bv0 bs3 g20 ca5"
                if wide
                else "bz2 bz4 bs3 g12"
            ).split()
            if retest
            else names
        )
        rounds = (
            48
            if retest
            else 32
            if m.isupper()
            and not generic
            and series not in ("wave", "gate4", "four", "probe55")
            else 24
        )
        for order in ("forward", "reverse"):
            ok = (dest / f"{order}-{m}.log").read_text().splitlines()[1:5]
            for line in ok:
                assert (
                    f".so {count} {rows * 2048} resource 62 27392 0 2 resource " in line
                )
                n = Path(line.split()[1]).stem
                regs = {
                    "bz4": 63,
                    "g18": 63,
                    "g19": 63,
                    "ci0": 61,
                    "cc3": 61,
                    "g24": 61,
                }.get(n, 64)
                scratch = {"g27": 8, "g29": 8, "g30": 24, "g31": 8}.get(n, 0)
                assert line.endswith(
                    f" {regs} 18572 {scratch} 2 capacity 72 blocks {rows}"
                )
        v = time_data(dest, m, seq, rounds, [f"mode {m} rows {rows} "], True)
        suffix = "复测" if retest else ""
        print(
            f"| [{labels[m]}{suffix}]({dest}/forward-{m}.log) | "
            + " | ".join(f"{metric(v, n):.2f}" for n in names)
            + " | "
            + diff(v, names[0], target)
            + " |"
        )
        for base in names:
            for n in names:
                if base == n:
                    continue
                g, mean, aa, label = diff(v, base, n).split(" | ")
                w.writerow(
                    [
                        m + suffix,
                        base,
                        n,
                        metric(v, base),
                        metric(v, n),
                        *g.split(" / "),
                        mean,
                        aa,
                        label,
                    ]
                )
labels = {m: labels[m] for m in profile}
idle(p / "status.log", 19 if derivative else 17)
assert (p / ("profile.log" if derivative else "exit.log")).read_text() == "OK\n"
print(
    "\n| 输入 | 版本 | 选择 μs | 修复 μs | VMEM 读 | VMEM 写 | LDS | VALU | TCC 命中 | TCC 未命中 |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
with open("packets.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "mode",
            "library",
            "index",
            "span_ns",
            "select_ns",
            "repair_ns",
            "idle_ns",
            "overlap_ns",
        ]
    )
    for m in labels:
        folder = p / m
        for task in ("stamp", "pmc"):
            log = (folder / f"{task}.log").read_text()
            assert not re.search(
                r"terminated by signal|segmentation fault|\[error\]|corrupted|traceback|error:",
                log,
                re.I,
            )
            assert re.findall(r"^ok ./([a-z0-9]+)\.so ", log, re.M) == names
            if task == "stamp":
                assert re.findall(r"^time ./([a-z0-9]+)\.so", log, re.M) == names * 8
            else:
                assert "HIP_PROF:finish" in log
        launches = (
            [n for n in names for _ in range(6)]
            + [n for n in names * 8 for _ in range(3)]
            + names * 9
        )
        with gzip.open(folder / "trace.csv.gz", "rt") as gz:
            events = list(csv.DictReader(gz))
        assert (
            len(events) == 312
            and len({(e["pid"], e["queue-id"], e["gpu-id"]) for e in events}) == 1
        )
        captures = {n: [] for n in names}
        obj = {}
        for i, n in enumerate(launches):
            start = int(events[2 * i]["BeginNs"])
            ops = []
            for j, event in enumerate(events[2 * i : 2 * i + 2]):
                name = ["ragged", "repair"][j]
                assert (
                    f"topk_{name}_kernel" in event["KernelName"]
                    and event["grd"] == ("876544" if m.isupper() else "442368")
                    and event["wgr"] == "1024"
                )
                assert event["obj"] == obj.setdefault((n, j), event["obj"])
                a, b = int(event["BeginNs"]) - start, int(event["EndNs"]) - start
                assert (
                    0 <= a < b
                    and event["gpu-id"] == "8"
                    and int(event["Index"]) == 2 * i + j
                )
                ops.append((a, b, name, event["queue-id"]))
            if 24 <= i < 120:
                span, gap, cost, idle_ns, busy = attribute(ops)
                assert gap == idle_ns and busy == 0 and sum(cost.values()) + gap == span
                overlap = max(0, ops[0][1] - ops[1][0])
                assert overlap < 1000
                w.writerow(
                    [m, n, i, span, cost["ragged"], cost["repair"], gap, overlap]
                )
                captures[n].append((cost["ragged"], cost["repair"]))
        assert len(set(obj.values())) == 8
        ctr = list(csv.DictReader((folder / "metrics.csv").open()))
        assert len(ctr) == 8
        for i, n in enumerate(names):
            assert (
                "topk_ragged_kernel" in ctr[2 * i]["KernelName"]
                and ctr[2 * i]["gpu-id"] == "6"
            )
            row = ctr[2 * i + 1]
            assert "topk_repair_kernel" in row["KernelName"] and row["gpu-id"] == "6"
            assert len(captures[n]) == 24
            med = [median(v) / 1000 for v in zip(*captures[n])]
            vals = [
                int(row["SQ_INSTS_" + k]) for k in ("VMEM_RD", "VMEM_WR", "LDS", "VALU")
            ]
            for k in ("TCC_HIT", "TCC_MISS"):
                vals.append(
                    sum(int(v) for key, v in row.items() if key.split("[")[0] == k)
                )
                assert vals[-1] > 0
            print(
                f"| [{labels[m]}]({p}/{m}/metrics.csv) | [{n}]({p}/{m}/trace.csv.gz) | {med[0]:.2f} | {med[1]:.2f} | "
                + " | ".join(map(str, vals))
                + " |"
            )

# Do not assign a marginal speedup to any record whose clocks overlap.
pk = list(csv.DictReader(Path("packets.csv").open()))
assert len(pk) == 768
alt = []
for m in labels:
    for n in names:
        points = [x for x in pk if x["mode"] == m and x["library"] == n]
        assert len(points) == 24
        clean = [x for x in points if int(x["overlap_ns"]) == 0]
        assert len(clean) >= 20
        for field in ("select_ns", "repair_ns", "span_ns"):
            alt.append(
                abs(
                    median(float(x[field]) for x in points)
                    - median(float(x[field]) for x in clean)
                )
                / 1000
            )
print(
    f"\n时间戳交叠 {sum(int(x['overlap_ns']) > 0 for x in pk)} 对，最大 {max(int(x['overlap_ns']) for x in pk)} ns。剔除后，各版各组的分段与跨度中位数最大变化 {max(alt):.3f} μs。"
)
