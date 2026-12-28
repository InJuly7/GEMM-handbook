#!/usr/bin/env python3
"""Run KDA's offline profiling tools, then audit coverage per kernel launch."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys


def audit(path, names, aliases):
    key = json.loads(path.read_text())
    raw = {x["name"]: x for x in json.loads(
        path.with_name(path.name.replace("metrics_key_", "metrics_all_", 1)).read_text())}
    missing, invalid, zeros, used = [], [], [], {}
    for name in names:
        value = key.get(name)
        candidates = [name, *aliases.get(name, ())]
        if type(value) not in (int, float) or not math.isfinite(value):
            (invalid if any(k in raw for k in candidates) else missing).append(name)
            continue
        if value == 0:
            zeros.append(name)
        if raw.get(name, {}).get("value") is None:
            for alt in candidates[1:]:
                if raw.get(alt, {}).get("value") == value:
                    used[name] = alt
                    break
    return dict(kernel=key["__kernel_name__"], raw_count=len(raw), total=len(names),
                valid=len(names) - len(missing) - len(invalid), missing=missing,
                invalid=invalid, zeros=zeros, aliases=used)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, action="append", required=True)
    cli.add_argument("--tag", action="append", required=True)
    cli.add_argument("--kernel")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--hotspots", action="store_true")
    args = cli.parse_args()
    scripts = Path("third-party/kda/skills/kernel-profiling/scripts").resolve()
    if not (scripts / "ncu_utils.py").is_file():
        cli.error("请从含 third-party/kda 的项目根目录运行")
    if len(args.report) != len(args.tag) or len(set(args.tag)) != len(args.tag):
        cli.error("每个报告需要一个独立 tag")
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", t) for t in args.tag):
        cli.error("tag 只使用字母, 数字, 下划线和短横线")
    if args.out.exists():
        cli.error("请指定新输出目录, 避免混入旧的分析结果")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(scripts))
    from ncu_utils import KEY_METRICS, KEY_METRIC_ALIASES

    options = ["--out", str(args.out)]
    for report, tag in zip(args.report, args.tag):
        if not report.is_file():
            cli.error(f"找不到报告 {report}")
        options.extend(["--report", str(report), "--tag", tag])
    if args.kernel:
        options.extend(["--kernel", args.kernel])

    def run(script):
        subprocess.run([sys.executable, "-B", str(scripts / script), *options], check=True)

    run("analyze_reports.py")
    coverage = {}
    for path in sorted(args.out.glob("metrics_key_*.json")):
        tag = path.stem[len("metrics_key_"):]
        row = audit(path, KEY_METRICS, KEY_METRIC_ALIASES)
        coverage[tag] = row
        print(f"{tag}: KDA {row['valid']}/{row['total']}, raw {row['raw_count']}", flush=True)
    for tag in args.tag:
        if not any(t == tag or t.startswith(tag + ".") for t in coverage):
            cli.error(f"{tag} 没有匹配的 KDA 输出")
    (args.out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if args.hotspots:
        run("extract_stall_hotspots.py")


if __name__ == "__main__":
    main()
