"""Audit the v2 → native → v3 reading order and the original grouped comparison."""

import csv
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean, median, quantiles

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "evidence/native-history"
# Hash the published logs with the local home prefix removed.
LOGS = {
    "random": "6877bf4a30efa714c00f8f3c9498078191eb3b932f7aba766ae2a8cbc0103d7a",
    "fake-prefix": "70733ce64bb7d6ea57d2991fb27a56e130a097497242cdae35162314a62ed751",
}
STEPS = ("V2_mma", "native3", "V3_reuse")


def historical(mode):
    path = HISTORY / f"{mode}.log"
    assert sha256(path.read_bytes()).hexdigest() == LOGS[mode], path
    lines = path.read_text().splitlines()
    assert lines[0].startswith("DEVICE BW1101 arch=gfx938") and lines[-1] == "ALL PASS"
    records = {}
    for i, line in enumerate(lines):
        if not line.startswith("PERF "):
            continue
        fields = dict(part.split("=", 1) for part in line.split()[1:])
        name = fields["version"]
        if name not in STEPS or fields["scope"] != "kernel_only":
            continue
        assert name not in records and fields["mode"].endswith("/" + mode)
        assert fields["persistent"] == "256" and fields["batch"] == "5"
        samples = list(map(float, lines[i + 1].split()))
        assert len(samples) == int(fields["rounds"]) == 20
        assert all(isfinite(x) and x > 0 for x in samples)
        assert samples == sorted(samples)
        # The benchmark averaged two float32 values before printing six decimals.
        assert isclose(median(samples), float(fields["median_us"]), rel_tol=1e-7)
        assert samples[0] == float(fields["min_us"])
        assert samples[17] == float(fields["p90_us"])
        records[name] = samples
    assert records.keys() == set(STEPS)
    return records


def verify_history():
    records = [historical(mode) for mode in LOGS]
    page = (ROOT / "screening.md").read_text()
    for j, name in enumerate(STEPS):
        times, gains, margins = [], [], []
        for cohort in records:
            x = cohort[name]
            times.append(f"{median(x):.2f} [{min(x):.2f}–{max(x):.2f}]")
            if j:
                prev = cohort[STEPS[j - 1]]
                assert max(x) < min(prev)
                gains.append(f"{1 - median(x) / median(prev):+.2%}")
                margins.append(f"{1 - max(x) / min(prev):.2%}")
        row = " | ".join([name, *times, " / ".join(gains) if gains else "起点"])
        assert f"| {row} |" in page, row
        if j:
            assert " / ".join(margins) in page, margins


def verify_pair(host, pages, mode):
    """Recompute each published paired comparison from raw samples."""
    suffix = 576 if mode else 64 * pages
    s4 = host == "S4-clean"
    device = ("BW1102", 72) if s4 else ("BW1101", 64)
    data = {}
    for order, ids in (("forward", range(2, 11)), ("reverse", range(10, 1, -1))):
        path = ROOT / f"native/{host}/raw/{order}-{pages}-{mode}.log"
        log = path.read_text()
        assert (
            f"prefix_tokens={pages * 64 - suffix} random_suffix_tokens={suffix}" in log
        )
        assert f"device={device[0]} arch=gfx938" in log and f"CU={device[1]} " in log
        checks = re.findall(r"^CHECK (.+)$", log, re.M)
        assert len(checks) == 10
        for i, row in enumerate(checks, 1):
            fields = dict(x.split("=") for x in row.split())
            assert int(fields["v"]) == i and fields["errors"] == "0"
            assert int(fields["kept"]) == (15465 if mode else 1920 * pages - 1815)
            assert int(fields["cpu"]) == (870 if pages == 1769 else 150) + mode * 90
        times = re.findall(r"^TIME (.+)$", log, re.M)
        assert len(times) == 31 * 2 * len(ids)
        for j, line in enumerate(times):
            rnd, offset = divmod(j, 2 * len(ids))
            sweep, pos = divmod(offset, len(ids))
            tag, i = sweep ^ (rnd % 2), ids[pos]
            *key, value = line.split()
            assert list(map(int, key)) == [rnd, tag, i, 32], (path, line)
            assert 0 < float(value) < float("inf")
            data.setdefault((order, tag, i), []).append(float(value))

    paired = host == "S6-paired"
    medians = [
        median(data["forward", 0, i] + data["reverse", 0, i]) for i in (2, 3, 4, 6)
    ]
    if pages == 1769 and (s4 or paired):
        route = (ROOT / "README.md").read_text()
        label = "零前缀" if mode else "全随机"
        a, b, c, d = medians
        if s4:
            assert (
                f"| {label} μs | {a:.2f} | **{b:.2f}** | {c:.2f} | {d:.2f} |" in route
            )
        assert f"{b / d:.3f}×" in route

    page = (
        ROOT / ("screening.md" if pages == 1769 or paired else "short.md")
    ).read_text()
    orders = ("forward", "reverse")
    mid = {k: median(v) for k, v in data.items()}
    names = {
        2: "v2",
        3: "N3P128" if s4 else "native3",
        4: "v3",
        6: "v12",
        8: "N2P128",
        10: "N2P32",
    }
    changes = {}
    for parent, target in [
        (2, 3),
        (3, 4),
        (3, 6),
        (8, 10) if s4 or paired else (None, 2),
    ]:
        samples = data["forward", 0, target] + data["reverse", 0, target]
        d = quantiles(samples, n=10, method="inclusive")
        band = f"{median(samples):.3f} [{d[0]:.3f}–{d[8]:.3f}]"
        if parent is None:
            assert f"| v2 起点 | {band} |" in page
            continue
        gains = [1 - mid[o, 0, target] / mid[o, 0, parent] for o in orders]
        noise = max(
            abs(mid[o, 1, i] / mid[o, 0, i] - 1)
            for o in orders
            for i in (parent, target)
        )
        direction = -1 if target == 10 and pages == 1769 else 1
        assert (
            all(direction * g > noise for g in gains)
            and direction * mean(gains) > 0.005
        )
        if paired:
            changes[target] = mean(gains)
            continue
        pair = " / ".join(f"{x:+.3%}" for x in gains)
        label = f"{names[parent]} → {names[target]}"
        if s4:
            label = f"{'Z' if mode else 'R'} | {label}"
        row = f"| {label} | {band} | {pair} | {mean(gains):+.3%} | {noise:.4%} |"
        assert row in page, row
    if paired:
        fields = [str(pages), "Z" if mode else "R"]
        fields.extend(f"{v:.3f}" for v in medians)
        fields.extend(f"{changes[i]:+.3%}" for i in (3, 4, 10))
        fields.append(f"{medians[1] / medians[3]:.3f}×")
        row = "| " + " | ".join(fields) + " |"
        assert row in page, row


def verify_conflicts():
    # Fit on S6 long random first. Check on short runs, another device,
    # both input distributions and all three hipprof passes.
    for host in ("S4-clean", "S6-clean"):
        for length in (1769, 256):
            for mode in (0, 1):
                for kind in ("pmc", "pmc-read", "pmc-write"):
                    path = (
                        ROOT / f"native/{host}/raw/{kind}-{length}-{mode}/metrics.csv"
                    )
                    with path.open() as stream:
                        records = list(csv.DictReader(stream))
                    assert len(records) == 9
                    for idx, rows, cap in (
                        (3, 3, 128),
                        (7, 3, 256),
                        (8, 2, 128),
                        (9, 3, 64),
                        (10, 2, 32),
                    ):
                        rec = records[idx - 2]
                        assert (
                            f"mqa{idx:02d}42paged_mqa_logits_grouped_native_fp8_kernelILi6ELi{rows}E"
                            in rec["KernelName"]
                        )
                        blocks = 30 // rows * min(cap, (length + 3) // 4)
                        assert int(rec["grd"]) == blocks * 256
                        expected = 384 * rows * blocks + 192 * (30 // rows) * length
                        assert int(rec["SQ_LDS_BANK_CONFLICT"]) == expected, (path, idx)


def verify_counters():
    """Check the S4 long random comparison against the indicated passes."""
    root = ROOT / "native/S4-clean"
    page = (ROOT / "coverage.md").read_text()
    sources = {
        "raw/pmc-1769-0/metrics.csv": (
            "SQ_INSTS_VMEM_RD",
            "SQ_LDS_BANK_CONFLICT",
            "SQ_WAIT_INST_LDS",
        ),
        "verified/math-1769-0/out.csv": ("SQ_INSTS_MMOP_FP8", "SQ_INSTS_BRANCH"),
        "verified/waits-1769-0/out.csv": ("SQ_WAIT_BARRIER", "SQ_WAIT_CNT_VM"),
    }
    for path, events in sources.items():
        with (root / path).open() as stream:
            rows = list(csv.DictReader(stream))
        selected = [rows[i - 2] for i in (3, 8, 4)]
        for row, symbol in zip(selected, ("mqa03", "mqa08", "mqa04")):
            assert symbol in row["KernelName"]
        for name in events:
            values = " | ".join(f"{int(float(r[name])):,}" for r in selected)
            assert f"| {name} | {values} |" in page, name


def verify_route():
    route = ["v1", "v2", "native", *(f"v{i}" for i in range(3, 13))]
    main = (ROOT / "README.md").read_text().split("## 优化路线")[1].split("\n## ")[0]
    assert re.findall(r"^\| \[.+?\]\(reports/(\w+)\.md\)", main, re.M) == route
    for i, name in enumerate(route):
        report = (ROOT / f"reports/{name}.md").read_text()
        header, first = report.split("\n## ", 1)
        assert first.startswith("建议的优化方向"), name
        for j in (i - 1, i + 1):
            if 0 <= j < len(route):
                assert f"({route[j]}.md)" in header, (name, route[j])
    for doc in ROOT.rglob("*.md"):
        for url in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if "://" in url or url.startswith("#"):
                continue
            file, _, fragment = url.partition("#")
            dest = doc.parent / file
            assert dest.exists(), (doc, url)
            if re.fullmatch(r"L\d+", fragment):
                assert 0 < int(fragment[1:]) <= len(dest.read_text().splitlines()), url


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_history()
    verify_pair("S6", 1769, 0)
    for length in (1769, 256):
        for mode in (0, 1):
            verify_pair("S4-clean", length, mode)
            verify_pair("S6-paired", length, mode)
    verify_conflicts()
    verify_counters()
    verify_route()
    print(
        "Verified 13 reports, 120 historical samples, 10,044 paired TIME records and 120 conflict counts"
    )
