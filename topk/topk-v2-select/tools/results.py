"""Validate individual process logs, compiler output and matching HCU launches."""

from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import re
import statistics as stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mqa-logits/tools"))
from diagnostics import counters

ROOT = Path("evidence")
sources = {f.stem: f for d in ("src",) for f in Path(d).glob("*.cu")}
records = {}
isa = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(name, rows):
    with (ROOT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(folder):
    env = (folder / "env.log").read_text()
    assert "25.10.0" in env and digest(Path("tools/test.sh").read_bytes()) in env
    for sha in sorted(folder.glob("*.sha")):
        name = sha.stem
        hashes = [x.split() for x in sha.read_text().splitlines()]
        assert hashes[0] == [digest(sources[name].read_bytes()), str(sources[name])]
        assert hashes[1][1] == name + ".so"
        raw = gzip.decompress((folder / (name + ".s.gz")).read_bytes())
        assert [digest(raw), name + ".s"] == hashes[2]
        assert "gfx938" in raw.decode()
        kernel_info = iter(
            re.findall(
                r"; Kernel info:\s+; codeLenInByte = (\d+)\s+; NumSgprs: (\d+)\s+; NumVgprs: (\d+)\s+; ScratchSize: (\d+).*?; Occupancy: (\d+)",
                raw.decode(),
                re.S,
            )
        )
        for stage, body in re.findall(
            r"Begin function \S*topk_(ragged|repair)_kernel.*?\n(.*?)End function",
            raw.decode(),
            re.S,
        ):
            ops = Counter(re.findall(r"^\t([a-z]\w+)", body, re.M))
            code, sgprs, vgprs, scratch, occupancy = map(int, next(kernel_info))
            assert scratch == 0
            row = dict(
                version=name,
                code_bytes=code,
                sgpr=sgprs,
                vgpr=vgprs,
                waves_per_eu=occupancy,
                stage=stage,
                read128=ops["ds_read_b128"],
                write128=ops["ds_write_b128"],
                wide=ops["global_load_dwordx4"],
                scalar=ops["global_load_dword"],
                barrier=ops["s_barrier"],
                wait=ops["s_waitcnt"],
                atomic=sum(
                    n for k, n in ops.items() if k.startswith(("ds_add", "ds_or"))
                ),
                signature=digest(body.encode()),
            )
            assert isa.setdefault((name, stage), row) == row
        assert next(kernel_info, None) is None
        for stage in ("ragged", "repair"):
            assert (name, stage) in isa


def load_ok(log, mode, *, driver="select"):
    error = re.search(
        r"terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:",
        log,
        re.I,
    )
    if error:
        raise ValueError(f"{mode} profiler or process failure: {error.group()}")
    lines = log.splitlines()
    rows = 48 if mode == "B" else 144 if mode == "L" else 856
    assert driver in ("select", "ak2")
    expected_mode = (
        {"A": "I", "I": "D", "X": "D", "K": "U", "Y": "U", "N": "U"}.get(mode, mode)
        if driver == "ak2"
        else mode
    )
    stride = dict(
        B=262148, L=819204, R=8192, T=16384, I=8192, O=16384, S=32772, M=65540
    ).get(expected_mode, 131076)
    assert (
        f"BW1102 gfx938:sramecc+:xnack- CU 72 wave 64 mode {mode} rows {rows} stride {stride}"
        in log
    )
    info = {}
    for line in lines:
        if not line.startswith("ok "):
            continue
        _, file, count, n, _, a, b, c, d, _, e, f, g, h, _, cap, _, grid = line.split()
        name = Path(file).stem
        assert name not in info and int(n) == rows * 2048
        if mode != "B":
            assert int(count) == (
                rows
                if expected_mode in "DJ"
                else 0
                if expected_mode in "FSMRTPUAWQVIOKX"
                else min(rows, 850)
            )
        text = sources[name].read_text()
        assert int(cap) == (rows if "p.capacity = rows;" in text else min(rows, 72))
        assert int(grid) == (
            rows
            if "blocks = rows;" in text
            else min(rows, 576 if "blocks = std::min(rows,4*" in text else 72)
        )
        info[name] = dict(
            count=int(count),
            cap=int(cap),
            grid=[rows, int(grid)],
            reg=[int(a), int(e)],
            lds=[int(b), int(f)],
            local=[int(c), int(g)],
            active=[int(d), int(h)],
        )
    assert info
    return info


def analyze(batch, modes, rounds, expected, *, driver="select"):
    folder = ROOT / batch
    checks = load_ok((folder / "B.log").read_text(), "B")
    assert list(checks) == expected, (batch, list(checks), expected)
    statuses = (folder / "status.log").read_text()
    assert len(
        re.findall(r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%", statuses, re.M)
    ) >= 1 + 5 * len(modes)
    for mode in modes:
        info = None
        for order in ("forward", "reverse"):
            log = (folder / f"{order}-{mode}.log").read_text()
            ok = load_ok(log, mode, driver=driver)
            assert list(ok) == (expected if order == "forward" else expected[::-1])
            if info is None:
                info = ok
            assert info == ok
            for name in ok:
                assert ok[name]["reg"] == checks[name]["reg"]
                row = records.setdefault(
                    (batch, mode, name),
                    dict(**info[name], A=[], B=[], times=[[], []], pmc=[{}, {}]),
                )
                row["A"].append([])
                row["B"].append([])
            schedule = []
            stages = []
            for line in log.splitlines():
                if line.startswith("time "):
                    _, file, t, tag, value = line.split()
                    name = Path(file).stem
                    schedule.append((name, int(t), int(tag)))
                    assert 0 < float(value) < 1e6
                    records[batch, mode, name]["AB"[int(tag)]][-1].append(float(value))
                if line.startswith("stage "):
                    _, file, t, a, b = line.split()
                    name = Path(file).stem
                    stages.append((name, int(t)))
                    for i, x in enumerate((a, b)):
                        assert float(x) > 0
                        records[batch, mode, name]["times"][i].append(float(x))
            assert schedule == [
                (n, t, (t + p) % 2) for t in range(rounds) for p in range(2) for n in ok
            ]
            assert stages == ([(n, t) for t in range(9) for n in ok])
        for kind in ("pmc", "pmc-read", "pmc-write"):
            d = folder / f"{kind}-{mode}"
            log = (d / "run.log").read_text()
            assert (
                "HIP_PROF:finish" in log
                and load_ok(log, mode, driver=driver) == info
                and list(load_ok(log, mode, driver=driver)) == expected
            )
            with (d / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 2 * len(expected)
            for idx, rec in enumerate(rows):
                name = expected[idx // 2]
                k = idx % 2
                stage = ("ragged", "repair")[k]
                row = records[batch, mode, name]
                assert (
                    int(rec["Index"]) == idx
                    and ("topk_" + stage + "_kernel") in rec["KernelName"]
                )
                assert (
                    rec["gpu-id"] == "6"
                    and rec["wave_size"] == "64"
                    and rec["wgr"] == "1024"
                )
                assert (
                    int(rec["grd"]) == row["grid"][k] * 1024
                    and int(rec["lds"]) == row["lds"][k]
                )
                assert (
                    int(rec["scr"])
                    == row["local"][k]
                    == (164 if name == "z_rank" and k == 1 else 0)
                )
                assert int(rec["BeginNs"]) <= int(rec["EndNs"])
                cnt = counters(rec, kind)
                assert cnt["SQ_INSTS_VALU"] > 0 or (k == 1 and row["count"] == 0)
                for key, value in cnt.items():
                    row["pmc"][k].setdefault(key, value)
        for name in expected:
            row = records[batch, mode, name]
            row["med"] = list(map(stats.median, row["A"]))
            row["noise"] = max(
                abs(stats.median(b) / a - 1) for a, b in zip(row["med"], row["B"])
            )
            all_times = sum(row["A"], [])
            row["us"] = stats.median(all_times)
            q = stats.quantiles(all_times, n=10, method="inclusive")
            row["range"] = (q[0], q[-1])


def compare(batch, mode, parent, child):
    a, b = (records[batch, mode, v] for v in (parent, child))
    gains = [1 - y / x for x, y in zip(a["med"], b["med"])]
    noise = max(a["noise"], b["noise"])
    return (*gains, stats.mean(gains), noise, min(gains) > noise)


def tables():
    times, pmc = [], []
    for (batch, mode, name), row in records.items():
        times.append(
            dict(
                batch=batch,
                mode=mode,
                version=name,
                overflow=row["count"],
                capacity=row["cap"],
                grid=row["grid"][1],
                us=row["us"],
                p10=row["range"][0],
                p90=row["range"][1],
                forward=row["med"][0],
                reverse=row["med"][1],
                noise=row["noise"],
            )
        )
        for i, stage in enumerate(("ragged", "repair")):
            pmc.append(
                dict(
                    batch=batch,
                    mode=mode,
                    version=name,
                    stage=stage,
                    grid=row["grid"][i],
                    regs=row["reg"][i],
                    lds=row["lds"][i],
                    scratch=row["local"][i],
                    active=row["active"][i],
                    stage_us=stats.median(row["times"][i]),
                    **row["pmc"][i],
                )
            )
    write("times.csv", times)
    write("counters.csv", pmc)
    write("isa.csv", list(isa.values()))
