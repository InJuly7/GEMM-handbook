"""Audit immutable records, event rotation, KDA traces and block logs."""

import sys
import gzip
import csv
import re
import tempfile
import subprocess
from pathlib import Path
from statistics import median
from hashlib import sha256
import numpy as np

sys.path.insert(0, "../../sparse/tools")
sys.path.insert(
    0, "../../../../third-party/kda/engine/skills/engine-profiling/tools/steady"
)
from paired import idle, time_data, metric, diff
from crit_path import attribute

names = "bs3 g08 g12 g15 g16 g17".split()
labels = dict(zip("abcdefg", "交错 随机 升序 降序 临界 不足 倒放".split()))
r = Path("results")
assert (r / "exit.log").read_text() == "OK\n"
idle(r / "status.log", 17)
idle(r / "standard/status.log", 5)
files = {}


def manifest(path, temp=None):
    for line in path.read_text().splitlines():
        key, name = line.split()
        p = Path(name)
        if p.is_absolute():
            continue
        binary = p.suffix == ".so" or name in (
            "rotating",
            "standard",
            "driver",
            "diag/clock",
            "bench",
        )
        if name == "bench":
            name = "driver"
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
                for root in (".", "..", "../..", "../../cross", "../../sparse")
            ] + [Path("..") / p.name]
        assert any(
            x.is_file() and sha256(x.read_bytes()).hexdigest() == key for x in choices
        ), name


with tempfile.TemporaryDirectory() as td:
    md = subprocess.check_output(
        [sys.executable, "-B", Path("inputs.py").resolve()], cwd=td
    )
    assert md == (r / "records.txt").read_bytes()
    manifest(r / "build.sha", Path(td))

records = {m: [] for m in labels}
for line in md.decode().splitlines():
    m, i, k, key = line.split()
    records[m].append((int(i), int(k), key))
for m in labels:
    assert sorted(t[0] for t in records[m]) == list(range(432))
for m in "bcdg":
    assert sorted(records[m]) == sorted(records["a"])
for name, sz, tail in [
    ("window", 1720320, "75 75 280 280"),
    ("check_outputs", 1064960, "143 143 24 24"),
]:
    h, s, *lines = (r / f"{name}.log").read_text().splitlines()
    assert "pci_bus_id=192," in h and s.endswith(str(sz))
    assert lines == [f"{n}.so {files[n + '.so']} ok {tail}" for n in names[-3:]]


def mapping(n, rows):
    ix = np.arange(rows)
    if n == "g15":
        return ix[::-1]
    if n in ("g16", "g17"):
        stride = 2 if n == "g16" else 16
        return (
            (ix % stride) * (rows // stride)
            + np.minimum(ix % stride, rows % stride)
            + ix // stride
        )
    return ix


for n in names[-3:]:
    for size in range(1, 2049):
        assert np.array_equal(np.sort(mapping(n, size)), np.arange(size))

print("| 行序 | " + " | ".join(names) + " | g12 → g15 正 / 逆 | 平均 | A/A | 结论 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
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
    for m in "abcdefgCH":
        dest = r / "standard" if m.isupper() else r
        v = time_data(
            dest,
            m,
            names,
            24,
            [f"mode {m} rows " + ("856" if m.isupper() else "432")],
            True,
        )
        print(
            f"| [{labels.get(m, m)}]({dest}/forward-{m}.log) | "
            + " | ".join(f"{metric(v, n):.2f}" for n in names)
            + " | "
            + diff(v, "g12", "g15")
            + " |"
        )
        for base in names:
            for n in names:
                if base == n:
                    continue
                g, mean, aa, label = diff(v, base, n).split(" | ")
                w.writerow(
                    [
                        m,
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
p = Path("prof")
manifest(p / "config.sha")
idle(p / "status.log", 14)
assert (p / "exit.log").read_text() == "OK\n"
print(
    "\n| 行序 | 版本 | 选择 μs | 修复 μs | VMEM 读 | VMEM 写 | LDS | VALU | TCC 命中 | TCC 未命中 |"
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
            assert re.findall(r"^ok ./([a-z0-9]+)\.so 432 884736", log, re.M) == names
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
            len(events) == 468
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
                    and event["grd"] == "442368"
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
            if 36 <= i < 180:
                span, gap, cost, idle_ns, busy = attribute(ops)
                assert gap == idle_ns and busy == 0 and sum(cost.values()) + gap == span
                overlap = max(0, ops[0][1] - ops[1][0])
                assert overlap < 1000
                w.writerow(
                    [m, n, i, span, cost["ragged"], cost["repair"], gap, overlap]
                )
                captures[n].append((cost["ragged"], cost["repair"]))
        assert len(set(obj.values())) == 12
        ctr = list(csv.DictReader((folder / "metrics.csv").open()))
        assert len(ctr) == 12
        for i, n in enumerate(names):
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
                f"| [{labels[m]}](prof/{m}/metrics.csv) | [{n}](prof/{m}/trace.csv.gz) | {med[0]:.2f} | {med[1]:.2f} | "
                + " | ".join(map(str, vals))
                + " |"
            )

diag = Path("diag")
manifest(diag / "build.sha")
idle(diag / "status.log", 7)
assert (diag / "exit.log").read_text() == "OK\n"
sys.path.insert(0, "../adaptive")
from model import ranks  # noqa: E402

probe_ranks = ranks(325634)[1]
print(
    "\n| 行序 | 库 | 跳过 / 失败 / 命中 | 块跨度 | 最后启动 | 90% 完成 | 末 10% | 跳过块 | 失败块 | 命中块 | 路径重叠 |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
with open("blocks.csv", "w") as output:
    writer = csv.writer(output)
    writer.writerow(
        [
            "mode",
            "version",
            "round",
            "block",
            "row",
            "id",
            "population",
            "path",
            "start_us",
            "end_us",
        ]
    )
    for m in labels:
        with gzip.open(diag / f"{m}.log.gz", "rt") as fp:
            assert f"mode {m} rows 432" in next(fp)
            for n in ("g08", "g12", "g15", "g17"):
                assert next(fp).startswith(f"ok ./diag/{n}.so 432 884736")
                assert next(fp).strip() == "clock 25000"
                row = mapping(n, 432)
                orig = np.array([records[m][i][0] for i in row])
                pop = np.array([records[m][i][1] for i in row])
                hits = (probe_ranks[orig] < pop[:, None]).sum(1)
                decision = np.where(
                    hits < (64 if n == "g08" else 40), 0, 1 + (pop >= 2047).astype(int)
                )
                population = np.bincount(decision, minlength=3)
                stats = []
                for rep in range(9):
                    buf = np.array(
                        [list(map(int, next(fp).split()[1:])) for _ in range(432)]
                    )
                    assert (buf[:, 0] == rep).all() and np.array_equal(
                        buf[:, 1], np.arange(432)
                    )
                    assert np.array_equal(buf[:, 2], row) and np.array_equal(
                        buf[:, 3], decision
                    )
                    s, e = (buf[:, 4:].T - buf[:, 4].min()) / 25
                    assert np.all(e > s)
                    for i in range(432):
                        writer.writerow(
                            [
                                m,
                                n,
                                rep,
                                i,
                                row[i],
                                orig[i],
                                pop[i],
                                decision[i],
                                s[i],
                                e[i],
                            ]
                        )
                    elapsed = e - s
                    end = e.max()
                    p90 = np.sort(e)[388]
                    order = np.argsort(np.r_[s, e])
                    t = np.r_[s, e][order]
                    active = []
                    for cat in (1, 2):
                        flag = (decision == cat).astype(int)
                        active.append(np.cumsum(np.r_[flag, -flag][order])[:-1] > 0)
                    overlap = np.diff(t)[active[0] & active[1]].sum()
                    stats.append(
                        [
                            end,
                            s.max(),
                            p90,
                            end - p90,
                            *[
                                np.median(elapsed[decision == k])
                                if population[k]
                                else None
                                for k in range(3)
                            ],
                            overlap,
                        ]
                    )
                forms = [
                    "—" if col[0] is None else f"{median(col):.2f}"
                    for col in zip(*stats)
                ]
                print(
                    f"| [{labels[m]}](diag/{m}.log.gz) | {n} | "
                    + " / ".join(map(str, population))
                    + " | "
                    + " | ".join(forms)
                    + " |"
                )
            assert next(fp, None) is None

# Do not assign a marginal speedup to any record whose clocks overlap.
pk = list(csv.DictReader(Path("packets.csv").open()))
assert len(pk) == 1008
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
rep = Path("replicas")
manifest(rep / "script.sha")
assert (rep / "exit.log").read_text() == "OK\n"
sigs = {}
with open("assembly.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(["name", "stage", "body_sha256"])
    for n in names:
        with gzip.open(rep / f"{n}.s.gz", "rt") as f:
            code = f.read()
        for k, body in re.findall(
            r"Begin function \S*topk_(ragged|repair)_kernel.*?\n(.*?)End function",
            code,
            re.S,
        ):
            sigs[n, k] = sha256(body.encode()).hexdigest()
            w.writerow([n, k, sigs[n, k]])
assert len(sigs) == 2 * len(names)
print("\n六版选择汇编共", len(set(sigs[n, "ragged"] for n in names)), "种正文哈希。")
contrasts = []
for seed in [325634, 329730, 333826, 337922, 342018, 346114]:
    d = rep / str(seed) if seed != 325634 else r
    if seed != 325634:
        idle(d / "status.log", 2)
        assert (d / "input.py").read_text() == Path("inputs.py").read_text().replace(
            "325634", str(seed)
        )
        with tempfile.TemporaryDirectory() as td:
            actual = subprocess.check_output(
                [sys.executable, "-B", (d / "input.py").resolve()], cwd=td
            )
            assert actual == (d / "records.txt").read_bytes()
            for record in (d / "files.sha").read_text().splitlines():
                key, name = record.split()
                if name == "input.py":
                    assert sha256((d / name).read_bytes()).hexdigest() == key
                elif name.endswith(".bin"):
                    assert sha256((Path(td) / name).read_bytes()).hexdigest() == key
                else:
                    assert files[name] == key
        by_mode = {
            m: sorted(
                t[2:] for t in actual.decode().splitlines() if t.startswith(m + " ")
            )
            for m in "abcdg"
        }
        assert all(rows == by_mode["a"] for rows in by_mode.values())
    for m in "abcdg":
        v = time_data(d, m, names, 24, [f"mode {m} rows 432"], True)
        for x in names:
            for y in names:
                if x == y:
                    continue
                gs, mean, noise, res = diff(v, x, y).split(" | ")
                contrasts.append(
                    [
                        seed,
                        m,
                        x,
                        y,
                        metric(v, x),
                        metric(v, y),
                        *gs.split(" / "),
                        mean,
                        noise,
                        res,
                    ]
                )
with open("replications.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "seed",
            "order",
            "base",
            "child",
            "base_us",
            "child_us",
            "forward",
            "reverse",
            "mean",
            "AA",
            "result",
        ]
    )
    w.writerows(contrasts)
print("\n| 行序 | 参考 → 候选 | 六批节时中位 | 提速 | 持平 | 未稳定 | 回退 |")
print("|---|---|---:|---:|---:|---:|---:|")
for m in "abcdg":
    for x, y in [
        ("g12", "g08"),
        ("g12", "g15"),
        ("g12", "g16"),
        ("g12", "g17"),
        ("bs3", "g15"),
    ]:
        rows = [t for t in contrasts if t[1:4] == [m, x, y]]
        assert len(rows) == 6
        pct = median(float(t[-3][:-1]) for t in rows)
        print(
            f"| {labels[m]} | {x} → {y} | {pct:+.3f}% | "
            + " | ".join(
                str(sum(t[-1] == k for t in rows))
                for k in ("提速", "持平", "未稳定", "回退")
            )
            + " |"
        )
