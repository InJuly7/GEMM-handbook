#!/usr/bin/env python3
"""Check one measured parent -> child edge against the local strategy catalog."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean, median


LIMIT = Fraction(1, 200)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def timing(row, side):
    require(row[side + "_ok"] is True, f"{side} 正确性未通过")
    values = row[side + "_us"]
    require(isinstance(values, list) and len(values) >= 3 and
            all(number(x) and x > 0 for x in values), f"{side} 至少需要三组有效正耗时")
    # Preserve decimal samples through the ratio and the two-round mean.
    return median(Fraction(str(x)) for x in values)


def screening(gain):
    if abs(gain) <= LIMIT:
        return "±0.5% 内，默认移入实验"
    if gain < 0:
        return "回退，默认移入实验"
    return "超过 +0.5%，主线候选"


def check(path, catalog, cases, target_case=None):
    edge = json.loads(path.read_text())
    lessons = json.loads(catalog.read_text())["lessons"]
    lesson = next((x for x in lessons if x["id"] == edge["strategy"]), None)
    require(lesson and lesson.get("path") and (catalog.parent / lesson["path"]).is_file(),
            "策略 ID 未对应到 handbook 的具体实验")
    parent, child = (path.parent / edge[key] for key in ("parent", "child"))
    require(parent.is_file() and child.is_file(), "找不到独立版本文件")
    require(not parent.samefile(child) and parent.stat().st_size and child.stat().st_size
            and parent.read_bytes() != child.read_bytes(), "源文件为空, 相同或共用")
    require(isinstance(edge["cases"], dict) and set(cases) <= edge["cases"].keys(),
            "缺少必测输入")
    require(target_case is None or target_case in cases, "目标输入必须列入 --case")
    passed = True
    for name, case in edge["cases"].items():
        noise, rounds = case["noise"], case["rounds"]
        require(number(noise) and 0 <= noise < 1, "噪声应为 [0, 1) 内的小数")
        require(isinstance(rounds, list) and len(rounds) >= 2, "缺少独立复测")
        gains = []
        for idx, row in enumerate(rounds, 1):
            a, b = timing(row, "parent"), timing(row, "child")
            gain = 1 - b / a
            gains.append(gain)
            ok = gain > Fraction(str(noise))
            passed &= ok
            print(f"{name} #{idx}  {float(a):g} -> {float(b):g} us  {float(a/b):.5f}x  "
                  f"耗时降幅 {float(gain):.3%}  噪声 {noise:.3%}  {'通过' if ok else '未通过'}")
        if name == target_case:
            require(len(gains) == 2, "主线筛选需要目标输入的正序和逆序两轮")
            target_gain = mean(gains)
    if target_case is not None:
        print(f"{target_case} 平均节时 {float(target_gain):+.6%}  {screening(target_gain)}")
    require(passed, "至少一轮未超过噪声，保留该版本，不计为稳定加速")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--target-case", help="另按指定必测输入的正逆两轮平均节时筛选主线")
    parser.add_argument("--catalog", type=Path,
                        default=Path("third-party/kernel-opt-handbook/curriculum.json"))
    args = parser.parse_args()
    try:
        check(args.step, args.catalog, args.case, args.target_case)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
