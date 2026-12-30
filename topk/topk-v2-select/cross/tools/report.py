"""Run from topk-v2-select/cross, sharing the validated metric parser."""

import contextlib
import io
import json
import re
from pathlib import Path
from statistics import median
import sys
import argparse

sys.path.insert(0, str(Path("../tools").resolve()))
sys.path.insert(
    0, str(Path("../../../.agents/skills/kernel-decompose/scripts").resolve())
)
from check_step import check
import results as r

schedule = {
    "base": ("CIXDJ", "q09 s66 u3 ak2"),
    "loads": ("CIXDJFU", "ak2 b01 b02 b03 b04 b05"),
    "probes": ("CIXDJFU", "ak2 b06 b07 b08 b09 b10"),
    "depth": ("CIXDJFU", "ak2 b02 b11 b12 b13 b14 b15"),
    "skip": ("CIXDJFUZH", "ak2 b02 b16 b17 b18 b19 b20"),
    "fold": ("CIXDJFU", "ak2 b02 b13 b20 b21 b22 b23 b24 b25"),
    "guard": ("CIXDJFUZH", "ak2 b02 b13 b26 b27 b28 b29 b30 b31"),
    "shortcut": ("CIXJFU", "ak2 b27 b29 b31 b32 b33 b34 b35 b36"),
    "confirm": ("CIXDJFUZHLRATOSMPNYKQVW", "q09 s66 u3 ak2 b31 b32 b36"),
    "reserve": ("CIXJFP", "ak2 b31 b32 b37 b38 b39 b40 b41 b42"),
    "focused": ("C", "ak2 b36 b32 b31 b34 b28 b02 b37 b38"),
    "short": ("AORTCIX", "ak2 b32 c01 c02 c03 c04 c05 c06"),
    "joint": ("CHDJIXZFL", "ak2 b32 aw1 ay3 av3 ay4"),
    "compact": ("ORTACIX", "ak2 c09 c08 c07 c05 c04 b32"),
    "combo": ("AORTCHDJIXF", "ak2 ay3 d01 d02 d03 d04 d05"),
    "retest": ("CIXDJFUZHLRATOSMPNYKQVW", "d04 ay3 d01 ak2"),
    "prefix": ("WPQTAOR", "d03 d02 d01 d04 ay3 ak2"),
    "paired": ("LJC", "ak2 ay3 bd2"),
    "spread": ("AORTCWPQ", "ak2 d04 d06 ay3"),
    "grouped": ("CHJXL", "ak2 ay3 bd2 bf1 bf2"),
    "gate": ("CHJLFX", "ak2 ay3 bd2 bf2 bg1"),
    "fusion": ("CHAORTLJ", "ak2 ay3 bh0 bj2 bn1 e01"),
    "wave": ("FHPCJL", "ak2 bn1 bn4 f01 f02 f03"),
}
addons = {
    "paired": ["bd2"],
    "spread": ["d06"],
    "grouped": ["bf1", "bf2"],
    "gate": ["bg1"],
    "fusion": ["bh0", "bj2", "bn1", "e01"],
    "wave": ["bn4", "f01", "f02", "f03"],
}
imported = addons["paired"] + addons["grouped"] + addons["gate"] + ["bh0"]
combo = [f"d{i:02d}" for i in range(1, 6)]
joint_sources = ["av3", "aw1", "ay3", "ay4"]
extended = joint_sources + [f"c{i:02d}" for i in range(1, 10)]
joint_sources = joint_sources + imported + ["bj2", "bn1"] + addons["wave"]
ay3_variants = combo + addons["spread"]
rejected = {f"b{i}" for i in range(16, 26)}
edges = json.loads(Path("edges.json").read_text())
driver = "4f8605b127521783586adcabd7a4af847b4545a3f045b325b0453ad22e49fedb"
bench = "2a6b548a1ac81fe836eee2a541e1f1a8f8f9919094fb51544455fa44c543da44"
libhash = {}
out = io.StringIO()
stats = []


def verify(batch, modes, names, archive):
    folder = r.ROOT / batch
    assert r.digest(Path("src/ak2.cu").read_bytes()) == driver
    env = (folder / "env.log").read_text()
    assert re.findall(r"^(\w{64})  bench$", env, re.M)[-1] == bench
    assert driver + "  src/ak2.cu" in env
    if archive:
        assert r.digest((archive / batch / "bench").read_bytes()) == bench
    for t in ["run.sh", "idle.sh", "check_outputs.py", "audit_inputs.py"]:
        path = Path("tools" if t == "run.sh" else "../tools") / t
        assert r.digest(path.read_bytes()) + "  tools/" + t in env
    records = (folder / "independent.log").read_text().splitlines()
    assert len(records) == len(names) + 2
    for n in names:
        lib = (folder / (n + ".sha")).read_text().splitlines()[1].split()[0]
        assert libhash.setdefault(n, lib) == lib
        if archive:
            assert r.digest((archive / batch / (n + ".so")).read_bytes()) == lib
        assert n + ".so " + lib + " ok 143 143 24 24" in records
    r.build(folder)
    r.analyze(batch, modes, 13, names, driver="ak2")
    for n in names:
        if n in addons["wave"]:
            assert (
                r.isa[n, "ragged"]["signature"] == r.isa["bn1", "ragged"]["signature"]
            )
        if n == "bj2":
            assert (
                r.isa[n, "ragged"]["signature"] == r.isa["bh0", "ragged"]["signature"]
            )
            assert (
                r.isa[n, "repair"]["signature"] != r.isa["bh0", "repair"]["signature"]
            )
        elif n in ("bn1", "e01"):
            assert (
                r.isa[n, "repair"]["signature"] == r.isa["bj2", "repair"]["signature"]
            )
        elif n in edges or n in imported:
            assert (
                r.isa[n, "repair"]["signature"]
                == r.isa["ay3" if n in ay3_variants + imported else "ak2", "repair"][
                    "signature"
                ]
            ), n
    print(batch, len(modes) * len(names))


def edge(batch, ms, p, n):
    cases = {}
    for m in ms:
        a, b = (r.records[batch, m, name] for name in [p, n])
        u, v, g, noise, ok = r.compare(batch, m, p, n)
        cases[m] = dict(
            noise=noise,
            rounds=[
                dict(
                    parent_us=x,
                    child_us=y,
                    parent_ok=p not in rejected,
                    child_ok=n not in rejected,
                )
                for x, y in zip(a["A"], b["A"])
            ],
        )
        stats.append(
            dict(
                batch=batch,
                parent=p,
                child=n,
                mode=m,
                base_us=a["us"],
                child_us=b["us"],
                select_us=median(b["times"][0]),
                repair_us=median(b["times"][1]),
                forward=u,
                reverse=v,
                noise=noise,
                mean=g,
                above_noise=ok,
                eligible=n not in rejected,
                passed=ok and g > 0.005 and n not in rejected,
            )
        )
    if n not in edges and n not in joint_sources:
        return
    strategy = {
        "b02": "software-prefetch",
        "b03": "loop-unroll",
        "b04": "atomic-contention",
        "b05": "hierarchical-reduction",
        "b06": "software-prefetch",
        "b07": "register-reuse",
        "b08": "register-reuse",
        "b09": "packed-predicate",
        "b11": "software-prefetch",
        "b12": "software-prefetch",
        "b13": "hierarchical-reduction",
        "b14": "atomic-contention",
        "b15": "register-reuse",
        "b16": "hierarchical-reduction",
        "b19": "hierarchical-reduction",
        "b26": "hierarchical-reduction",
        "b32": "hierarchical-reduction",
        "b35": "warp-reduction",
        "b37": "atomic-contention",
        "b38": "atomic-contention",
        "b40": "software-prefetch",
        "b41": "software-prefetch",
        "b42": "software-prefetch",
        "c01": "register-reuse",
        "c02": "register-reuse",
        "c03": "register-reuse",
        "c04": "packed-predicate",
        "c05": "packed-predicate",
        "c06": "hierarchical-reduction",
        "c07": "packed-predicate",
        "c08": "register-reuse",
        "c09": "register-reuse",
        "bj2": "hierarchical-reduction",
        "f01": "register-reuse",
        "f02": "register-reuse",
        "f03": "register-reuse",
        "bn1": "packed-predicate",
        **{
            v: "register-reuse" if v in ("d03", "d04") else "packed-predicate"
            for v in combo
        },
    }.get(n, "radix-histogram-select")
    if p == "b29" and n == "b32":
        strategy = "radix-histogram-select"
    file = r.ROOT / "steps" / f"{batch}-{p}-{n}.json"
    file.write_text(
        json.dumps(
            dict(
                parent=f"../../src/{p}.cu",
                child=f"../../src/{n}.cu",
                strategy=strategy,
                cases=cases,
            )
        )
        + "\n"
    )
    with contextlib.redirect_stdout(out):
        print(file)
        if n in rejected:
            print("撤回。短修复不变量被破坏，禁止采纳。")
            return
        try:
            check(
                file,
                Path("../../../third-party/kernel-opt-handbook/curriculum.json"),
                list(ms),
                ("O" if n in ("c04", "c07", "c08", "c09", "d01", "d02", "d05") else "A")
                if n.startswith(("c", "d", "e")) or (p == "bj2" and n == "bn1")
                else "C",
            )
        except ValueError as e:
            if not str(e).startswith("至少一轮未超过噪声"):
                raise
            print(e)


def page(b, ms, names):
    lines = [
        f"# {b} · ak2 同输入对照",
        "[入口](../README.md) · [原始计时](../evidence/times.csv) · [PMC](../evidence/counters.csv)",
        "单位 μs。各格按完整 TopK、选择、修复的顺序列出中位数。后两项独立计时，不能直接相加。",
    ]
    if b == "joint":
        lines.append(
            "本批用未修改的 ak2 驱动交叉验证联合版本。aw1、av3、ay3、ay4 采用各自的修复实现，不计入选择优化路线。表中的选择计数与[修复计数](../evidence/counters.csv)按内核分开。"
        )
    if b == "gate":
        lines.append(
            "bg1 以有效长度 262144 为界切换，仅影响满足平台检查前提的分支。[同卡分段与切换点检查](groups.md)"
        )
    if b == "wave":
        lines.append(
            "[单波修复的对照与采样反例](wave_analysis.md)。F 和 P 无溢出，仅作对照。"
        )
    if b == "fusion":
        lines.append(
            "bh0 → bj2 只改修复，bj2 → bn1 使用 d04 的短行选择，bn1 → e01 只移动短行采样点。[分段及压力测试](fusion_analysis.md)"
        )
    if b == "grouped":
        lines.append(
            "外部冻结库使用同一 ak2 驱动。bf1 两组并预取，bf2 三组且未预取，不能将差距完全归于分组大小。"
        )
    if b == "paired":
        lines.append(
            "bd2 是外部冻结对照，使用两个 64 位整数检查一个 float4 是否与平台完全相同，失配按单项处理。修复与 ay3 相同。"
        )
    if b == "spread":
        lines.append("d06 仅移动 d04 的采样坐标，仍以 lane 32 为中心。")
    if b in ("combo", "retest", "prefix"):
        lines.append(
            "d01–d05 仅替换 ay3 的寄存器短行选择，保留压缩与修复。[组合分析](combination.md)"
        )
    if set(names) & rejected:
        lines.append(
            "**b16–b25 已撤回。** 表内为指定输入的诊断计时。压缩后可能不足 K 个相同副本，破坏短修复前提。[反例](../tools/reject.py) · [修正版](guard.md)"
        )
    table = [
        "| 输入 | " + " | ".join(names) + " | 复测 |",
        "|---|" + "---:|" * len(names) + "---|",
    ]
    for m in ms:
        recs = [r.records[b, m, n] for n in names]
        vals = [
            f"{x['us']:.2f} / {median(x['times'][0]):.1f} / {median(x['times'][1]):.1f}"
            for x in recs
        ]
        table.append(
            f"| [{m}](../evidence/{b}/forward-{m}.log) | "
            + " | ".join(vals)
            + f" | [逆序](../evidence/{b}/reverse-{m}.log) |"
        )
    lines.append("\n".join(table))
    for p, n in dict.fromkeys(
        (x["parent"], x["child"]) for x in stats if x["batch"] == b
    ):
        title = (
            edges[n]["change"] if n in edges and edges[n]["parent"] == p else "交叉验证"
        )
        if (p, n) in (("b31", "b32"), ("b34", "b36")):
            title = "热桶原子回写前先做 32 线程归约"
        lines.append(f"## [{p}](../src/{p}.cu) → [{n}](../src/{n}.cu) · {title}")
        if n in edges or n in joint_sources:
            patch = (
                f"../patches/{p}-{n}.diff"
                if Path(f"patches/{p}-{n}.diff").exists()
                else None
            )
            lines.append(
                (f"[差异]({patch}) · " if patch else "")
                + f"[配对](../evidence/steps/{b}-{p}-{n}.json) · [设备汇编](../evidence/{b}/{n}.s.gz) · [额外校验](../evidence/{b}/independent.log)"
            )
        rows = [
            "| 输入 | 父正 / 逆 | 子正 / 逆 | 正序节时 | 逆序节时 | 平均节时 | A/A | 过线 | 选择 VALU | 选择 LDS 冲突 | 选择 VMEM 读 |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        for m in ms:
            a, c = (r.records[b, m, k] for k in [p, n])
            u, v, g, noise, ok = r.compare(b, m, p, n)
            counts = [
                " → ".join(f"{x['pmc'][0][event]:,}" for x in (a, c))
                for event in (
                    "SQ_INSTS_VALU",
                    "SQ_LDS_BANK_CONFLICT",
                    "SQ_INSTS_VMEM_RD",
                )
            ]
            rows.append(
                f"| [{m}](../evidence/{b}/pmc-{m}/metrics.csv) | {a['med'][0]:.2f} / {a['med'][1]:.2f} | {c['med'][0]:.2f} / {c['med'][1]:.2f} | {u:+.3%} | {v:+.3%} | {g:+.3%} | {noise:.3%} | {'撤回' if n in rejected else '是' if ok and g > 0.005 else '否'} | "
                + " | ".join(counts)
                + " |"
            )
        lines.append("\n".join(rows))
    Path(f"reports/{b}.md").write_text("\n\n".join(lines) + "\n")


def main():
    assert __debug__
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    (r.ROOT / "steps").mkdir(exist_ok=True)
    for b, (ms, group) in schedule.items():
        if args.partial and not (r.ROOT / b).exists():
            continue
        names = group.split()
        verify(b, ms, names, args.bin)
        pairs = (
            [
                ("q09", "s66"),
                ("q09", "u3"),
                ("q09", "ak2"),
                ("s66", "ak2"),
                ("u3", "ak2"),
            ]
            if b == "base"
            else [
                (edges[n]["parent"], n)
                for n in names
                if n in edges and edges[n]["parent"] in names
            ]
        )
        if b != "base":
            pairs.extend(("ak2", n) for n in names if n in edges)
        if b in ("short", "compact"):
            pairs.extend(("b32", n) for n in names if n.startswith("c"))
            if b == "compact":
                pairs.append(("c07", "c04"))
        if b == "combo":
            pairs.extend(("ay3", n) for n in combo)
            pairs.append(("d05", "d02"))
        if b == "prefix":
            pairs.extend(("ay3", n) for n in names if n in combo)
        if b == "grouped":
            pairs.extend(
                [
                    ("ay3", "bd2"),
                    ("ay3", "bf1"),
                    ("ay3", "bf2"),
                    ("bd2", "bf1"),
                    ("bd2", "bf2"),
                    ("bf1", "bf2"),
                ]
            )
        if b == "wave":
            pairs.extend(
                [
                    ("bn1", "bn4"),
                    ("bn1", "f01"),
                    ("f01", "f02"),
                    ("f02", "f03"),
                    ("f03", "bn4"),
                    ("bn1", "f02"),
                    ("bn1", "f03"),
                ]
            )
        if b == "fusion":
            pairs.extend(
                [
                    ("ay3", "bh0"),
                    ("bh0", "bj2"),
                    ("bj2", "bn1"),
                    ("ay3", "bn1"),
                    ("bh0", "bn1"),
                    ("bj2", "e01"),
                    ("ay3", "e01"),
                    ("bh0", "e01"),
                ]
            )
        if b == "gate":
            pairs.extend(
                [
                    ("ay3", "bd2"),
                    ("ay3", "bf2"),
                    ("ay3", "bg1"),
                    ("bd2", "bg1"),
                    ("bf2", "bg1"),
                ]
            )
        if b == "paired":
            pairs.append(("ay3", "bd2"))
        if b == "spread":
            pairs.extend([("ay3", "d04"), ("ay3", "d06")])
        if b == "retest":
            pairs.extend([("ay3", "d04"), ("d01", "d04"), ("ak2", "ay3")])
        if b == "joint":
            pairs.extend(
                [
                    ("aw1", "ay3"),
                    ("av3", "ay4"),
                    ("b32", "aw1"),
                    ("b32", "ay3"),
                    ("b32", "ay4"),
                    ("ak2", "ay3"),
                ]
            )
        if b == "confirm":
            pairs.extend(
                (old, n) for old in ("q09", "s66", "u3") for n in names if n in edges
            )
        if b in ("shortcut", "focused"):
            pairs.append(("b34", "b36"))
        if b in ("shortcut", "confirm", "reserve", "focused"):
            pairs.append(("b31", "b32"))
        for p, n in dict.fromkeys(pairs):
            edge(b, ms, p, n)
        page(b, ms, names)
    r.tables()
    r.write("compare.csv", stats)
    (r.ROOT / "checks.log").write_text(out.getvalue())
    print("libraries", len(libhash))


if __name__ == "__main__":
    main()
