"""Offline verification and KDA summary. Run in the project root."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import driver

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "codex-output/h20-shape")
BASE = "square_stream"
NAMES = [BASE, "split_wait", "tma_a", "long_k", "raster8", "thin_stream"]
FULL = ["two_full", "one_full"]
PACK = ["two_copy", "one_copy"]
CASES = ["integer", "uniform"]
CROSS = [BASE, "split_wait", "raster8", "both"]


def read(path):
    return json.loads(path.read_text())


def check_run(folder):
    tools = Path(__file__).resolve().parents[1]
    cross = folder == ROOT / "cross"
    manifest = ((ROOT if cross else folder) / "hashes.txt").read_text().splitlines()
    shared = driver.ROOT / "experiments/src/legacy/shared"
    if f"{driver.digest(shared / 'main.cu')}  shared/main.cu" in manifest:
        assert f"{driver.digest(driver.ROOT / 'benchmark.hpp')}  shared/benchmark.hpp" in manifest
    for row in manifest:
        sha, source = row.split()
        path = Path(source)
        # The original H20 run recorded scripts under SM90/ before the move.
        if path.parent == Path("SM90") and path.suffix in {".py", ".sh"}:
            snapshot = ROOT / "runner" / path.name
            path = snapshot if snapshot.is_file() else Path("tools") / path
        if path.parts[0] == "tools":
            path = tools / path.relative_to("tools")
        elif path.parts[0] in {"SM80", "SM90", "shared", "dispatch"}:
            group = {"SM80": "shared", "SM90": "dispatch"}.get(path.parts[0], path.parts[0])
            path = tools.parents[1] / "experiments/src/legacy" / group / path.name
        if path.name in {"main.cu", "benchmark.hpp"}:
            if path.name == "benchmark.hpp":
                path = driver.ROOT / path.name
            assert driver.matches_legacy(path, sha), source
            continue
        data = path.read_bytes()
        if source == "SM90/bridge.cu":
            assert driver.digest(path) == driver.INDEX["bridge"]["current"]
            assert sha == driver.INDEX["bridge"]["original"]
            continue
        assert hashlib.sha256(data).hexdigest() == sha, source
    with (folder / "gpu.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    clocks = sorted(
        {
            (r[3].strip(), r[4].strip())
            for r in rows
            if len(r) == 8 and int(r[7].split()[0]) > 1500
        }
    )
    assert clocks, folder
    print(folder, "GPU samples >1500 MiB:", clocks)
    for n in CROSS if cross else NAMES:
        d = folder / "src" / n
        cfg = read(d / "config.json")
        code = (d / "kernel.cu").read_text()
        asm = gzip.open(d / "sass.gz", "rt").read()
        assert "HGMMA.64x64x16.F16" in asm
        assert ("UTMALDG." in asm) == (n == "tma_a")
        assert "-lineinfo" in (d / "cmdline.json").read_text()
        assert (
            cfg["mma_type"] == "wgmma"
            and cfg["num_sms"] == 78
            and cfg["num_ctas_per_sm"] == 2
        )
        assert cfg["block_shape"] == (
            [64, 256, 32]
            if n == "thin_stream"
            else [128, 128, 64 if n == "long_k" else 32]
        )
        assert cfg["warp_shape"] == [64, 32, cfg["block_shape"][2]]
        for key, val in [
            ("UseStreamK", True),
            ("UseF16Accum", True),
            ("UseWarpSpec", False),
            ("NumStages", 3),
            ("NumThreads", 256),
            ("UseTmaA", n == "tma_a"),
            ("UseTmaB", False),
            ("UseTmaBS", False),
            ("UseTmaC", False),
            ("WgmmaSplitIssueWait", n in ("split_wait", "both")),
            ("RasterGroupM", 8 if n in ("raster8", "both") else 1),
        ]:
            value = str(val).lower() if isinstance(val, bool) else f"{val}u"
            assert f"k{key} = {value};" in code, (n, key)
        for axis in ("block_shape", "warp_shape"):
            for dim, v in zip("MNK", cfg[axis]):
                assert f"{axis.upper()}_{dim} = {v};" in code
        if n == "both":
            continue
        assert (d / "kernel.cubin").read_bytes() == (
            ROOT / "src" / n / "kernel.cubin"
        ).read_bytes()
    runs = []
    expected = (CROSS if cross else NAMES + FULL) + ["repeat"]
    for ix in range(8 if cross else 6):
        trial = read(folder / f"trial{ix}.json")
        assert set(trial) == set(CASES)
        for case, data in trial.items():
            assert set(data["checks"]) == set(data["ms"]) == set(expected)
            assert set(data["pack_ms"]) == set(PACK)
            for k, c in data["checks"].items():
                assert c["count"] == 4096 * 8192 and c["nonfinite"] == 0
                assert 0 <= c["rel_L2"] <= (0 if case == "integer" else 0.02)
                if case == "integer":
                    assert c["max_abs"] == 0
            for v in (data["ms"] | data["pack_ms"]).values():
                assert len(v) == 7 and min(v) > 0
        runs.append(trial)
    return runs


def timed(runs, case, baseline=BASE):
    data = [r[case] for r in runs]
    values = {
        n: [median((r["ms"] | r["pack_ms"])[n]) for r in data]
        for n in data[0]["ms"] | data[0]["pack_ms"]
    }
    result = {}
    for name, v in values.items():
        parent = FULL[0] if name in FULL else PACK[0] if name in PACK else baseline
        p = values[parent]
        delta = [100 * (1 - a / b) for a, b in zip(v, p)]
        result[name] = dict(
            ms=median(v),
            range_ms=[min(v), max(v)],
            process_ms=v,
            parent=parent,
            median_reduction_pct=median(delta),
            paired_pct=delta,
            wins=sum(x > 0 for x in delta),
            speedup=median(p) / median(v),
        )
        if name not in PACK:
            result[name]["max_relative_l2"] = max(
                r["checks"][name]["rel_L2"] for r in data
            )
    return result


def profile(cross=False):
    folder = ROOT / "cross" if cross else ROOT
    reports = folder if cross else folder / "ncu"
    names_to_read = ["both"] if cross else NAMES + FULL
    d = folder / "kda"
    if not d.exists():
        cmd = [sys.executable, "-B", ".agents/skills/kernel-report/scripts/analyze.py"]
        for n in names_to_read:
            cmd += ["--report", str(reports / f"{n}.ncu-rep"), "--tag", n]
        with (folder / "kda.log").open("w") as f:
            subprocess.run(
                cmd + ["--out", str(d), "--hotspots"],
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    with gzip.open(ROOT / "metrics.gz", "rt") as f:
        available = {
            line.split()[0] for line in f if line.strip() and not line[0].isspace()
        }
    coverage = read(d / "coverage.json")
    out = {}
    for n in names_to_read:
        keys = sorted(k for k in coverage if k == n or k.startswith(n + "."))
        log = (reports / f"{n}.log").read_text()
        assert (
            len(keys)
            == log.count("==PROF== Profiling")
            == {FULL[0]: 3, FULL[1]: 2}.get(n, 1)
        ), (n, keys)
        assert "==PROF== Report:" in log
        out[n] = []
        for i, k in enumerate(keys):
            row = coverage[k]
            assert (
                row["valid"] + len(row["missing"]) == row["total"]
                and not row["invalid"]
                and not set(row["missing"]) & available
            ), (k, row["missing"], row["invalid"])
            raw = {x["name"]: x["value"] for x in read(d / f"metrics_all_{k}.json")}
            gemm = "humming<" in row["kernel"]
            assert gemm == (i == len(keys) - 1), k
            if gemm:
                assert (
                    raw["launch__grid_size"] == 156 and raw["launch__block_size"] == 256
                )
            else:
                assert "elementwise_kernel" in row["kernel"]
                assert (
                    raw["launch__grid_size"] == 131072
                    and raw["launch__block_size"] == 128
                )
            assert (d / f"stall_hotspots_{k}.txt").stat().st_size > 100
            spread = 100 * (
                1 - raw["sm__cycles_active.min"] / raw["sm__cycles_active.max"]
            )
            names = [
                "sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed",
                "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                "launch__registers_per_thread",
                "launch__shared_mem_per_block_dynamic",
                "smsp__inst_executed.sum",
                "dram__bytes_read.sum",
                "dram__bytes_write.sum",
                "lts__t_sector_hit_rate.pct",
                "sm__cycles_elapsed.avg.per_second",
                "smsp__warps_eligible.avg.per_cycle_active",
            ]
            if not gemm:
                for op in ("ld", "st"):
                    for metric in ("sectors", "requests"):
                        names.append(
                            f"l1tex__t_{metric}_pipe_lsu_mem_global_op_{op}.sum"
                        )
            info = {x: raw[x] for x in names}
            info.update(
                tag=k, sm_spread_pct=spread, valid=row["valid"], total=row["total"]
            )
            out[n].append(info)
            print(k, row["valid"], row["total"], *(round(raw[x], 3) for x in names))
    return out


if __name__ == "__main__":
    summary = {}
    all_trials = []
    for folder in (ROOT, ROOT / "confirm"):
        trials = check_run(folder)
        all_trials.extend(trials)
        group = "initial" if folder == ROOT else "confirmation"
        summary[group] = {}
        for case in CASES:
            results = timed(trials, case)
            summary[group][case] = results
            jitter = max(abs(x) for x in results["repeat"]["paired_pct"])
            print(group, case, f"A/A max {jitter:.4f}%")
            for name, r in results.items():
                print(
                    f"{name:15} {r['ms']:.6f} ms  {r['median_reduction_pct']:+.4f}%  {r['wins']}/6"
                )
    summary["combined"] = {case: timed(all_trials, case) for case in CASES}
    summary["profiles"] = profile()
    if (ROOT / "cross").exists():
        trials = check_run(ROOT / "cross")
        summary["cross"] = {}
        for case in CASES:
            results = timed(trials, case)
            for parent in CROSS[1:3]:
                results[f"both_vs_{parent}"] = timed(trials, case, parent)["both"]
            summary["cross"][case] = results
            for name, r in results.items():
                print(
                    case,
                    name,
                    f"{r['ms']:.6f} ms  {r['median_reduction_pct']:+.4f}%  {r['wins']}/8",
                )
        summary["profiles"].update(profile(cross=True))
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
