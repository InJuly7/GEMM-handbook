#!/usr/bin/env python3
"""Compare a candidate against its baseline. This does not certify the inputs or authorize deployment."""

import argparse
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import median


def require(test, message):
    if not test:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"重复字段 {key}")
        result[key] = value
    return result


def number(x):
    require(
        type(x) is int or (isinstance(x, Decimal) and x.is_finite()), "需要有限数值"
    )
    require(x > 0, "耗时必须大于零")
    return Fraction(x)


def samples(values, count=None):
    require(isinstance(values, list) and len(values) >= 3, "每组至少三个批均值")
    require(count is None or len(values) == count, "配对样本数量不同")
    return median(number(x) for x in values)


def mainline_threshold(noise):
    return max(Fraction(1, 100), 2 * noise)


def measure(case, tags, limit, regression):
    require(isinstance(case, dict), "用例格式错误")
    rows = case["rounds"]
    require(isinstance(rows, list) and len(rows) == 2, "须有正序和逆序两轮")
    separate = "aa" in case
    errors, gains, times = [], [], []
    if separate:
        aa = case["aa"]
        require(isinstance(aa, dict) and set(aa) == set(tags), "独立 A/A 版本不匹配")
        for pair in aa.values():
            require(isinstance(pair, list) and len(pair) == 2, "每版需两次 A/A 中位数")
            errors.append(abs(number(pair[1]) / number(pair[0]) - 1))
    for i, row in enumerate(rows):
        require(isinstance(row, dict), "轮次格式错误")
        order = ("forward", "reverse")[i]
        require(row.get("order", order) == order, "正逆序标记错误")
        pair = []
        for side in ("parent", "child"):
            label = "基线" if side == "parent" else "候选"
            require(row[side + "_ok"] is True, f"{label}正确性未通过")
            values = row[side + "_us"]
            t = samples(values, len(row["parent_us"]) if pair else None)
            pair.append(t)
            key = side + "_aa_us"
            if separate:
                require(key not in row, "不可混用两套 A/A 口径")
            else:
                errors.append(abs(samples(row[key], len(values)) / t - 1))
        times.extend(pair)
        gains.append(1 - pair[1] / pair[0])
    noise = max(errors)
    if "noise" in case:
        stated = case["noise"]
        require(type(stated) in (int, Decimal), "noise 需为小数")
        require(
            0 <= stated and abs(Fraction(stated) - noise) <= Fraction(1, 10**10),
            "noise 与 A/A 重算不符",
        )
    gain = sum(gains) / 2
    losses = [-g if regression == "direct" else 1 - 1 / (1 - g) for g in gains]
    if limit is None:
        if min(gains) > noise and gain >= mainline_threshold(noise):
            result = "提速"
        elif min(losses) > noise:
            result = "回退"
        elif max(losses) > noise:
            result = "未稳定"
        else:
            result = "未见回退, 未达提速条件"
    # Explicit fixed limits reproduce historical comparisons.
    elif min(gains) > noise and gain > limit:
        result = "提速"
    elif min(losses) > noise and sum(losses) / 2 > limit:
        result = "回退"
    elif max(map(abs, gains)) <= limit and noise <= limit:
        result = "阈内"
    else:
        result = "未稳定"
    return times, gains, gain, noise, result


def scenario_cases(cases, scenario):
    """Select a predeclared scenario before treating extra cases as guards."""
    require(isinstance(cases, dict) and all(k.strip() for k in cases), "用例名错误")
    require(all(isinstance(case, dict) for case in cases.values()), "用例格式错误")
    if scenario is None:
        require(not any("scenario" in case for case in cases.values()),
                "含场景标签的记录须用 --scenario 指定一条主线")
        return cases
    for name, case in cases.items():
        label = case.get("scenario")
        require(isinstance(label, str) and label and label == label.strip(),
                f"{name} 缺少有效的 scenario 标签")
    selected = {name: case for name, case in cases.items() if case["scenario"] == scenario}
    require(selected, f"找不到场景 {scenario}")
    return selected


def evaluate(data, targets, guards, limit=None, regression="direct", scenario=None):
    require(regression in ("direct", "swap"), "未知回退口径")
    require(limit is not None or regression == "direct", "历史 swap 口径须指定 --min-pct")
    require(targets, "至少需要一个主测用例")
    require(isinstance(data, dict), "输入应为对象")
    tags = []
    for side in ("parent", "child"):
        name = data[side]
        require(isinstance(name, str) and name.strip(), "版本名为空")
        tags.append(Path(name).stem)
    require(all(tags) and tags[0] != tags[1], "请给两个版本使用不同的短名称")
    cases = scenario_cases(data["cases"], scenario)
    require(not targets & guards, "主测与保护用例重名")
    missing = (targets | guards) - cases.keys()
    require(not missing, f"缺少用例 {sorted(missing)}")
    results = {}
    for name, case in cases.items():
        try:
            results[name] = measure(case, tags, limit, regression)
        except (KeyError, ValueError) as err:
            raise ValueError(f"{name} 检查失败, {err}") from err
    if any(r[-1] == "回退" for r in results.values()):
        decision = "有回退, 检查反例或保留专用候选"
    elif any(r[-1] == "未稳定" for r in results.values()):
        decision = "换序或换批复测"
    elif all(results[k][-1] == "提速" for k in targets):
        decision = "主测提速, 参与选优, 获胜后须独立复测" if limit is None else "主测提速, 进入独立复测"
    else:
        decision = "主测收益不足"
    return results, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--scenario", help="只复算该场景内的主测和保护组")
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--guard", action="append", default=[])
    parser.add_argument("--min-pct", type=Fraction,
                        help="显式使用固定百分比复算历史结果, 省略时按主线动态门槛")
    parser.add_argument(
        "--regression",
        choices=("direct", "swap"),
        default="direct",
        help="direct 以基线耗时为分母, swap 交换对照, 以候选耗时为分母",
    )
    args = parser.parse_args()
    try:
        limit = None
        if args.min_pct is not None:
            require(0 <= args.min_pct < 100, "min-pct 范围为 [0,100)")
            limit = args.min_pct / 100
        data = json.loads(
            args.file.read_text(encoding="utf-8"),
            parse_float=Decimal,
            object_pairs_hook=unique,
        )
        results, decision = evaluate(
            data, set(args.target), set(args.guard), limit, args.regression, args.scenario
        )
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as err:
        parser.error(str(err))
    mode = "主线动态门槛" if limit is None else "固定阈值复算 (不判主线准入)"
    if args.scenario is not None:
        print(f"场景 {args.scenario}")
    print(f"{data['parent']} -> {data['child']}  {mode}  回退口径 {args.regression}")
    for name, (times, gains, gain, noise, result) in results.items():
        a, b, c, d = (float(t) for t in times)
        threshold = mainline_threshold(noise) if limit is None else limit
        role = "主测" if name in args.target else "保护"
        print(
            f"{role} {name}  正 {a:.4f} -> {b:.4f} us  逆 {c:.4f} -> {d:.4f} us  "
            f"{float(gains[0]):+.4%} / {float(gains[1]):+.4%}  "
            f"平均节时 {float(gain):+.4%} ({(a-b+c-d)/2:+.4f} us)  "
            f"等效加速比 {float(1 / (1 - gain)):.6f}x  "
            f"A/A {float(noise):.4%}  提速门槛 {float(threshold):.4%}  {result}"
        )
        if args.regression == "swap":
            back = [1 - 1 / (1 - g) for g in gains]
            print(
                f"  换回基线节时 {float(back[0]):+.4%} / {float(back[1]):+.4%}  均值 {float(sum(back) / 2):+.4%}"
            )
    print(decision)


if __name__ == "__main__":
    main()
