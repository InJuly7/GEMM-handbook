"""Verify both distributions, audit the specialization and run the project's edge checks."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from variants import BRIDGE, TARGET, variants

root = Path(sys.argv[1] if len(sys.argv) > 1 else "codex-output/humming-steps")
edges = root / "edges"
edges.mkdir(parents=True, exist_ok=True)
specs = BRIDGE | variants()
cases = ["integer", "uniform"]
rounds = [json.loads((root / f"{r}.json").read_text()) for r in ("r1", "r2", "aa")]
catalog = {
    x["id"]: x["path"]
    for x in json.load(open("third-party/kernel-opt-handbook/curriculum.json"))[
        "lessons"
    ]
}


def source(name):
    return root / "src" / name / ("entry.cu" if name in BRIDGE else "kernel.cu")


def samples(name, case):
    return [r[case][name]["ms"] for r in rounds]


def noise(name, case):
    meds = [median(v) for v in samples(name, case)]
    return (max(meds) - min(meds)) / median(meds)


def mid(name, case):
    return median(sum(samples(name, case), []))


def check(parent, child, strategy):
    data = dict(
        strategy=strategy,
        parent=os.path.relpath(source(parent), edges),
        child=os.path.relpath(source(child), edges),
        cases={},
    )
    for case in cases:
        data["cases"][case] = dict(
            noise=max(noise(parent, case), noise(child, case)),
            rounds=[
                dict(
                    parent_ok=True,
                    child_ok=True,
                    parent_us=[1000 * x for x in a],
                    child_us=[1000 * x for x in b],
                )
                for a, b in list(zip(samples(parent, case), samples(child, case)))[:2]
            ],
        )
    path = edges / f"{parent}-{child}.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    p = subprocess.run(
        [
            sys.executable,
            ".agents/skills/kernel-decompose/scripts/check_step.py",
            str(path),
            "--case",
            "integer",
            "--case",
            "uniform",
        ],
        capture_output=True,
        text=True,
    )
    path.with_suffix(".txt").write_text(p.stdout + p.stderr)
    if p.returncode and "至少一轮未超过噪声" not in p.stderr:
        raise RuntimeError(p.stderr)
    return not p.returncode


for r in rounds:
    for case in cases:
        assert set(r[case]) == set(specs) | {"pack", "repacked"}
        assert len(r[case]["pack"]) == 7 and min(r[case]["pack"]) > 0
        for name in [*specs, "repacked"]:
            t = r[case][name]
            assert (
                t["count"] == 33554432
                and not t["nonfinite"]
                and len(t["ms"]) == 7
                and min(t["ms"]) > 0
            )
            assert 0 <= t["rel_L2"] <= (0 if case == "integer" else 0.02)
            if case == "integer":
                assert t["max_abs"] == 0

assert all(specs["humming"][2][k] == v for k, v in TARGET.items())
assert all(v is True for k, v in specs["humming"][2].items() if k not in TARGET)
summary = {}
for name, (parent, strategy, cfg) in specs.items():
    p = source(name)
    text = p.read_text()
    asm = gzip.open(p.parent / "sass.gz", "rt").read()
    if cfg:
        assert json.loads((p.parent / "config.json").read_text()) == json.loads(
            json.dumps(cfg)
        )
        assert "kUseF16Accum = true;" in text and "kUseFlatWeight = true;" in text
        for key, value in [
            ("UseWarpSpec", cfg["use_warp_spec"]),
            ("UseStreamK", cfg["use_stream_k"]),
        ] + [
            ("UseTma" + s.upper(), cfg.get("use_tma_" + s, cfg["use_tma"]))
            for s in ("a", "b", "bs", "c")
        ]:
            assert f"k{key} = {str(value).lower()};" in text, (name, key)
        for key, value in [
            ("RasterGroupM", cfg["raster_group_m"]),
            ("NumStages", 3),
            ("NumCtasPerSm", 2),
        ]:
            assert f"k{key} = {value}u;" in text
        for key in ("block_shape", "warp_shape"):
            for axis, n in zip("MNK", cfg[key]):
                assert f"{key.upper()}_{axis} = {n};" in text
        if cfg["mma_type"] == "wgmma":
            assert "HGMMA.64x64x16.F16" in asm
        else:
            assert "HMMA.16816.F16" in asm
        assert ("UTMALDG." in asm) == cfg["use_tma"]
        assert ("UTMASTG." in asm) == cfg.get("use_tma_c", cfg["use_tma"])
        assert "-lineinfo" in (p.parent / "cmdline.json").read_text()
    else:
        assert f"#define {name.upper()}\n" in text
        assert "HMMA.16816.F16" in asm and "LDGSTS." in asm
    passed = check(parent, name, strategy) if strategy else None
    vals = {case: mid(name, case) for case in cases}
    summary[name] = dict(
        parent=parent,
        strategy=strategy,
        passed=passed,
        ms=vals,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        rel_L2=max(r["uniform"][name]["rel_L2"] for r in rounds),
        tflops=2 * 4096 * 8192 * 8192 / (vals["uniform"] * 1e9),
    )
    print(name, *(round(v, 5) for v in vals.values()), passed)
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def link(name):
    return f"[{name}]({os.path.relpath(source(name), 'gemm/fp16/experiments/report/legacy/dispatch')})"


lines = [
    "# H20-3e 上的 FP16 HGEMM 分解实测",
    "",
    "M/N/K = 4096/8192/8192。每项对比 cuBLAS FP32 参考的全部 33,554,432 个输出。整数完全一致，随机输入要求相对 L2 ≤ 2%。表中 23 项均通过。",
    "",
    "每个耗时取三轮共 21 个批均值的中位数。倍速为直接父项耗时除以本项耗时。距终点按随机耗时计算，正值表示更慢。**通过**指两组输入的两次独立配对降幅均超过三轮测出的波动，父项未过的分支在本地通过也不跨接主线。",
    "",
    f"点击实现查看实际编译入口，点击判定查看逐轮数据。[返回结论](README.md) · [相邻配置改动](../../../../tools/legacy/SM90/variants.py) · [全部数据]({os.path.relpath(root, 'gemm/fp16/experiments/report/legacy/dispatch')}/)",
]
for name, (parent, strategy, cfg) in specs.items():
    if name in ("register_reuse", "humming_mma", "square_wgmma"):
        title = {
            "register_reuse": "从现有最快实现对齐布局和调度",
            "humming_mma": "沿 Humming 代码路径恢复目标配置",
            "square_wgmma": "改变引入顺序的交叉对照",
        }[name]
        lines += [
            "",
            "## " + title,
            "",
            "| 编译入口 | 直接父项 | 策略 | 整数 ms | 倍速 | 随机 ms | 倍速 | 距终点 | 性能判定 |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    lesson = (
        f"[{strategy}](../../../../../../third-party/kernel-opt-handbook/{catalog[strategy]})"
        if strategy
        else "—"
    )
    row = [link(name), parent or "—", lesson]
    for case in cases:
        duration = mid(name, case)
        row.extend(
            [
                f"{duration:.4f}",
                f"{mid(parent, case) / duration:.4f}×" if parent else "—",
            ]
        )
    label = "起点" if not parent else "框架对照"
    if strategy:
        label = "通过" if summary[name]["passed"] else "未过"
        label = f"[{label}]({os.path.relpath(edges / f'{parent}-{name}.txt', 'gemm/fp16/experiments/report/legacy/dispatch')})"
    row += [f"{duration / mid('humming', 'uniform') - 1:+.2%}", label]
    lines.append("| " + " | ".join(row) + " |")
lines += [
    "",
    "## 随机输入的波动和精度",
    "",
    "| 实现 | 批均值范围 ms | TFLOP/s | 最大相对 L2 |",
    "|---|---:|---:|---:|",
]
for n, item in summary.items():
    v = sum(samples(n, "uniform"), [])
    lines.append(
        f"| {n} | {min(v):.4f}–{max(v):.4f} | {item['tflops']:.2f} | {item['rel_L2']:.4%} |"
    )
for case in cases:
    pack = median(sum([r[case]["pack"] for r in rounds], []))
    print(case, "pack", pack, "including pack", mid("repacked", case))
Path("gemm/fp16/experiments/report/legacy/dispatch/results.md").write_text("\n".join(lines) + "\n")

# Profiles are optional in a timing-only reproduction.
if (root / "kda/coverage.json").exists():
    coverage = json.loads((root / "kda/coverage.json").read_text())
    with gzip.open(root / "metrics.gz", "rt") as f:
        available = {
            line.split()[0] for line in f if line.strip() and not line[0].isspace()
        }
    for name, entry in coverage.items():
        log = (root / f"ncu/{name}.log").read_text()
        assert log.count("==PROF== Profiling") == 1 and "==PROF== Report:" in log
        assert "PASS uniform " + name in log
        assert (
            not set(entry["missing"]).intersection(available) and not entry["invalid"]
        )
        assert entry["valid"] + len(entry["missing"]) == entry["total"]
        raw = {
            m["name"]: m["value"]
            for m in json.loads((root / f"kda/metrics_all_{name}.json").read_text())
        }
        cfg = specs[name][2]
        if cfg:
            assert "humming<" in entry["kernel"]
            assert raw["launch__grid_size"] == 156
            threads = 32
            for block, warp in zip(cfg["block_shape"], cfg["warp_shape"]):
                threads *= block // warp
            assert raw["launch__block_size"] == threads + 128 * cfg["use_warp_spec"]
        elif name == "register_reuse":
            assert "hgemm_register_reuse" in entry["kernel"]
            assert [raw[f"launch__grid_dim_{a}"] for a in "xyz"] == [16, 32, 4]
            assert raw["launch__block_size"] == 256
        assert (root / f"kda/stall_hotspots_{name}.txt").stat().st_size > 100
        spread = 1 - raw["sm__cycles_active.min"] / raw["sm__cycles_active.max"]
        print(
            name,
            f"KDA {entry['valid']}/{entry['total']} SM active cycle spread {spread:.3%}",
        )

if (root / "recheck").is_dir():
    from itertools import permutations

    labels = dict(a="humming", b="square_stream", c="thin_stream")
    checks = []
    for order in permutations(labels):
        path = root / "recheck" / ("".join(order) + ".json")
        record = json.loads(path.read_text())
        checks.append(record)
        for case in cases:
            assert [k for k in record[case] if k in labels.values()] == [
                labels[k] for k in order
            ]
            for name in [*labels.values(), "repacked"]:
                t = record[case][name]
                assert (
                    t["count"] == 33554432
                    and not t["nonfinite"]
                    and len(t["ms"]) == 7
                    and min(t["ms"]) > 0
                )
                assert 0 <= t["rel_L2"] <= (0 if case == "integer" else 0.02)
    for case in cases:
        for name in labels.values():
            values = [median(r[case][name]["ms"]) for r in checks]
            wins = sum(
                v < median(r[case]["humming"]["ms"]) for v, r in zip(values, checks)
            )
            print(
                case,
                name,
                f"median of medians {median(values):.5f} ms; range {min(values):.5f}–{max(values):.5f}; faster than default {wins}/6",
            )
