#!/usr/bin/env python3
"""Check one measured parent -> child edge against the local strategy catalog."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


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
    return median(values)


def check(path, catalog, cases):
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
    passed = True
    for name, case in edge["cases"].items():
        noise, rounds = case["noise"], case["rounds"]
        require(number(noise) and 0 <= noise < 1, "噪声应为 [0, 1) 内的小数")
        require(isinstance(rounds, list) and len(rounds) >= 2, "缺少独立复测")
        for idx, row in enumerate(rounds, 1):
            a, b = timing(row, "parent"), timing(row, "child")
            ok = b < a * (1 - noise)
            passed &= ok
            print(f"{name} #{idx}  {a:g} -> {b:g} us  {a/b:.5f}x  "
                  f"耗时降幅 {(a-b)/a:.3%}  噪声 {noise:.3%}  {'通过' if ok else '未通过'}")
    require(passed, "至少一轮未超过噪声, 不能进入主线")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--catalog", type=Path,
                        default=Path("third-party/kernel-opt-handbook/curriculum.json"))
    args = parser.parse_args()
    try:
        check(args.step, args.catalog, args.case)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
