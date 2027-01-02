"""Check FP16 experiment headers and build the mainline-first reading index."""
import argparse
from pathlib import Path
import re
from typing import NamedTuple


class Experiment(NamedTuple):
    name: str
    mainline: str
    baseline: str
    direction: str
    change: str


HEADER = re.compile(
    r"// ([\w-]+) \| mainline=([\w-]+) \| baseline=([\w-]+) \| direction=([\w+-]+)"
    r"(?: \| |\n// )change=([^|\n]+)"
)


def parse(text, src):
    match = HEADER.fullmatch(text)
    if not match or match[5].strip() in ("", "-") or match[4] == "-":
        raise ValueError(f"{src}: invalid experiment metadata")
    return Experiment(*match.groups())


def header(src):
    lines = src.read_text().splitlines()
    legacy = "legacy" in src.parts
    item = parse("\n".join(lines[1:3]) if legacy else lines[1], src)
    if sum(" | mainline=" in line for line in lines) != 1:
        raise ValueError(f"{src}: duplicate experiment metadata")
    if item.name != src.stem or (legacy and item.mainline != "-"):
        raise ValueError(f"{src}: wrong ID or mainline")
    if not lines[3 if legacy else 2].startswith("// 思路来源: "):
        raise ValueError(f"{src}: missing provenance")
    return item


def source_root(name, plan, mainline):
    seen = set()
    while name != "-" and name not in mainline:
        if name in seen or name not in plan:
            raise ValueError(f"invalid baseline chain at {name}")
        seen.add(name)
        name = plan[name]["parent"]
    if name != "-" and name not in plan:
        raise ValueError(f"baseline outside measurement batch: {name}")
    return "-" if name == "-" else plan[name].get("capture", mainline[name].stem)


def validate(src, plan, mainline):
    item = header(src)
    spec = plan[item.name]
    root = source_root(item.name, plan, mainline)
    if (item.mainline, item.baseline, item.direction) != (root, spec["parent"], spec["strategy"]):
        raise ValueError(f"{src}: expected mainline={root}, baseline={spec['parent']}, direction={spec['strategy']}")
    if src.parent.name == "controls" and root == "-":
        raise ValueError(f"{src}: missing mainline")
    return item


def previous_source(src):
    """Rebuild the exact pre-metadata header, keeping every other byte for SHA checks."""
    n, _, parent, strategy, change = header(src)
    title = change.replace(", ", "，").replace(" x ", "×")
    lines = src.read_bytes().splitlines(keepends=True)
    if "legacy" not in src.parts:
        lines[1] = f"// {n} | {parent} | {strategy} | {title}\n".encode()
    else:
        if src.suffix == ".hpp":
            label = f"{n} | parent: {parent} | {strategy}"
        else:
            if n == "mma" and (parent, strategy) == ("-", "baseline"):
                parent, strategy = "无", "Humming MMA 基线"
            label = f"{n}.cu | 父版 {parent} | {strategy}"
        title = re.sub(r"\.( |$)", "。", title.replace(" + ", "、"))
        lines[1:3] = [f"// {label}\n// {title}\n".encode()]
    return b"".join(lines)


def legacy_sources(legacy):
    from legacy.SM90.variants import BRIDGE

    paths = set()
    for pattern in ("shared/*/*.hpp", "standalone/*.cu"):
        group = {}
        for src in legacy.glob(pattern):
            item = header(src)
            if item.name in group:
                raise ValueError(f"{src}: duplicate ID")
            group[item.name] = {"parent": item.baseline}
            paths.add(src)
        if not group:
            raise ValueError(f"missing historical kernels: {pattern}")
        for name in group:
            source_root(name, group, {})

    src = legacy / "dispatch/flat_weight.hpp"
    entries = [parse(s.strip(), src) for s in src.read_text().splitlines() if " | mainline=" in s]
    if [e.name for e in entries] != ["flat_weight", "persistent", "prefetch_256"]:
        raise ValueError(f"{src}: expected all flat weight configurations")
    for entry in entries:
        if entry.mainline != "-" or (entry.baseline, entry.direction) != BRIDGE[entry.name][:2]:
            raise ValueError(f"{src}: inconsistent with BRIDGE for {entry.name}")
    launch = (legacy / "shared/launch.hpp").read_text()
    registered = {legacy / "shared" / p for p in re.findall(r'^#include "(.+\.hpp)"', launch, re.M)}
    if registered != {p for p in paths if p.suffix == ".hpp"}:
        raise ValueError("shared experiments differ from launch.hpp")
    return paths | {src}


def record(src):
    path = src.parents[2] / "report" / src.parent.name / f"{src.stem}.md"
    if not path.is_file() or not (text := path.read_text().strip()):
        raise ValueError(f"{path}: missing experiment record. Mark unmeasured experiments 待测")
    return path, "待测" if "待测" in text.splitlines()[0] else "报告"


def main():
    from lineage import BASE, CAPTURE, EXTRA, HISTORY, MAINLINE, ORIGINAL_BASE, TRACKS, inventory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the mainline index after validation")
    args = parser.parse_args()
    root = BASE / "experiments"
    paths = legacy_sources(root / "src/legacy")
    rows = []
    for track in TRACKS:
        files = inventory(track)
        if track == "humming":
            files.update(EXTRA)
        for name, src in files.items():
            if name in MAINLINE:
                continue
            paths.add(src)
            if name in HISTORY or name in EXTRA:
                _, parent, direction, change = src.read_text().splitlines()[1][3:].split(" | ")
                report = root / "report/intermediate" / (src.stem + ".md")
                if not report.is_file():
                    raise ValueError(f"missing intermediate report: {report}")
                base = HISTORY["p15_next_a" if track == "humming" else ORIGINAL_BASE[name]]
                direct = "-" if parent == "-" else f"[{parent}](../{files[parent].relative_to(BASE)})"
                rows.append(f"| [{base.stem}](../{base.relative_to(BASE)}) | [{name}]({src.relative_to(root)}) | "
                            f"{direct} | {direction} | {change} | [归档报告]({report.relative_to(root)}) |")
                continue
            item = header(src)
            report, label = record(src)
            if item.mainline == "-":
                continue
            result = f"[{label}]({report.relative_to(root)})"
            baseline = files[item.baseline]
            link = Path("..") / baseline.relative_to(BASE)
            origin = next(HISTORY[k] for k in HISTORY if CAPTURE[k] == item.mainline)
            rows.append(f"| [{origin.stem}](../{origin.relative_to(BASE)}) | "
                        f"[{name}]({src.relative_to(root)}) | [{item.baseline}]({link}) | "
                        f"{item.direction} | {item.change} | {result} |")

    # The shared driver defines fill() for inputs. It is not a GEMM variant.
    kernels = {p for p in (root / "src").rglob("*") if p.suffix in {".cu", ".cuh", ".hpp", ".h"}
               and "__global__" in p.read_text()} - {root / "src/legacy/cooperative.hpp"}
    if paths != kernels:
        raise ValueError(f"untracked or missing experiment kernels: {paths ^ kernels}")

    index = root / "MAINLINE.md"
    lines = ["# 按主线查 FP16 实验", "", "[维护方法](MAINTENANCE.md) | [独立还原和历史实验](README.md)", "",
             "[next_a 重选与补丁](report/reselection/README.md). 预排分支统一从 next_a 查找, 原采集批首直接基线为 -, 另有对 next_a 的失败配对. 对照保留实验当时的来源 (可能已归档), 直接基线使用测量 ID. 同一主线下的实验可能采用不同基线, 不能据此直接排序.", "",
             "| 主线来源 | 实验源码 | 直接基线 | 方向 | 改动 | 记录 |", "|---|---|---|---|---|---|",
             *sorted(rows)]
    expected = "\n".join(lines) + "\n"
    if args.write:
        index.write_text(expected)
    elif not index.is_file() or index.read_text() != expected:
        raise ValueError(f"{index} is stale. Run {Path(__file__).name} --write")
    print(f"OK: {len(paths)} experiment files, {len(rows)} mainline-derived experiments")


if __name__ == "__main__":
    main()
