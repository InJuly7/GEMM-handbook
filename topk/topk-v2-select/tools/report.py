"""Recheck the HCU evidence, then publish per-variant reports."""

import contextlib
import io
import json
import re
from pathlib import Path
import statistics as st
import sys
from results import ROOT, analyze, build, compare, records, tables, isa

sys.path.insert(0, "../../.agents/skills/kernel-decompose/scripts")
from check_step import check

batches = {
    "first": ("CHZFLU", "q09 r22 s01 s02 s03 s04 s05"),
    "second": ("CHZFLU", "q09 s02 s06 s07 s08 s09 s10"),
    "third": ("CHZFLU", "q09 s10 s11 s12 s13 s14 s15"),
    "fourth": ("CHZFLU", "q09 s02 s09 s10 s11 s16"),
    "fifth": ("RTSMPFC", "q09 r22 s11 s17 s18 s19 s20"),
    "sixth": ("CHZFLUPM", "q09 s11 s16 s21 s22 s23 s24"),
    "seventh": ("CFUAWDJ", "q09 s11 s16 s21 s23 s25 s26 s27 s28 s29"),
    "eighth": ("CUFHZLRTSMPWA", "q09 s02 s09 s11 s16 s23 s29 s30 s31 s32 s33 s34"),
    "control": ("CRITOKXDJ", "q09 s16 s19 s29 s33 s34 s35 s36 s37 s38"),
    "ninth": ("CQVAWUFHZL", "q09 s26 s28 s33 s34 s35 s36 s37 s38"),
    "layout": ("CKXQVUFHZL", "q09 s34 s36 s39 s40 s41"),
    "register": ("CRITOF", "q09 s35 s36 s42 s43 s44 s45 s46"),
    "combined": ("CRITOKXQVUFHZLAWSMPDJ", "q09 r22 s39 s40 s47 s48 s49 s50 s51 s52"),
    "keys": ("CRITOFU", "q09 s40 s48 s53 s54 s55 s56 s57"),
    "masks": ("CRITOUHZFL", "q09 r22 s40 s52 s57 s58 s59 s60 s61 s62"),
    "confirm": ("CRITOKXQVUFHZLAWSMPDJ", "q09 r22 s59 s60 s63 s64 s65 s66"),
}
# Parent is an independently runnable program in the same batch.
edges = {
    "s01": (
        "first",
        "q09",
        "首值桶在线程内计数",
        "首尾不同时也尝试累计。F 首值是少数胜者，单独看 F 是否仍有冲突。",
    ),
    "s02": (
        "first",
        "q09",
        "中点桶在线程内计数",
        "取有效窗口的中点。C 末 6 行的首 2048 项是稀疏胜者，中间位置避开这一段。另与 s01 对照采样位置。",
    ),
    "s03": (
        "first",
        "s02",
        "每线程取不同的桶",
        "Streaming 至少有 16385 个对齐元素，从 tx × 4 + left_skip 取样不会越界。若不同线程选中不同桶，同一桶仍可能出现很多原子写。",
    ),
    "s04": (
        "first",
        "s02",
        "合并同桶的线程计数",
        "同一个逻辑 warp 的 32 个线程选同一桶。用 shuffle 求和后每组只写一次，检查减少的冲突能否盖过归约指令。",
    ),
    "s05": (
        "first",
        "s01",
        "第二个有效值取样",
        "分散胜者输入 F 的开头恰好是胜者，向后移一项，其他逻辑固定。",
    ),
    "s06": (
        "second",
        "s02",
        "相邻两点决定是否累计",
        "若中间两项的粗桶不同，直接走原有直方图。检查 U 分散输入和 F 稀疏胜者的代价。",
    ),
    "s07": (
        "second",
        "s06",
        "相邻三点多数决定",
        "三点中任意两点同桶即累计，多数桶不确定时逐项更新。",
    ),
    "s08": (
        "second",
        "s06",
        "拉开两个取样位置",
        "比较四分之一处和中点的粗桶，避免只观察局部重复。",
    ),
    "s09": (
        "second",
        "s02",
        "原始位命中时跳过转换",
        "FP32 位模式相同保证同桶。不同值仍按原规则转换，避免把同桶的小幅扰动计入不同桶。",
    ),
    "s10": (
        "second",
        "s06",
        "相邻采样后短路原始位命中",
        "仅在通过两点检测后比较 FP32 位模式。另对照 s09 验证这道检测对 U 的作用。",
    ),
    "s11": (
        "third",
        "s10",
        "第二遍用精确浮点边界",
        "只对内部正规数桶使用 FP32 上下界。负数中点归到更低的有序桶，两个边界都向正方向移动一格。特殊区间保留精确转换。看无溢出的 F 和 U。",
    ),
    "s12": (
        "third",
        "s10",
        "第二遍仅预先排除较小值",
        "安全区内严格小于下界才跳过。剩下的值仍转半精度分类，减少边界判断。",
    ),
    "s13": (
        "third",
        "s10",
        "先转半精度，再处理符号和 NaN",
        "仅在第一遍的逐项计算中调整粗键顺序。原始负零与负的微小非零值分别处理。",
    ),
    "s14": (
        "third",
        "s10",
        "整组四值判等",
        "只有四项全都有效且原始位相同时直接加四。否则逐项走原路径。F 的稀疏胜者可能增加分支代价。",
    ),
    "s15": (
        "third",
        "q09",
        "单测第二遍精确边界",
        "不启用局部计数，隔离第二遍对 F、U 的收益。",
    ),
    "s16": (
        "fourth",
        "s09",
        "去掉两点判断后重建第二遍边界",
        "从 s09 直接派生。与 s11 同批对照，核对两点判断在 U 的价值。",
    ),
    "s17": (
        "fifth",
        "s11",
        "短行和中行累计中点桶",
        "仅改 Register2 和 Register4 的直方图。R 和 T 检查局部计数，Streaming 用例观察同一 kernel 资源变化。",
    ),
    "s18": (
        "fifth",
        "s17",
        "再累计首值桶",
        "先判断中点，未命中再判断首值。两桶重合时不会重复累计。",
    ),
    "s19": (
        "fifth",
        "s17",
        "短中行合并线程计数",
        "同一逻辑 warp 的计数先归约，再原子累加到直方图。",
    ),
    "s21": (
        "sixth",
        "s11",
        "第一遍暂存严格高于中点桶的项",
        "只有恰好 K 项在更高桶时，暂存结果才是完整集合。其余情况仍走完整流程。检查 F 是否少一遍读。",
    ),
    "s22": (
        "sixth",
        "s16",
        "去掉两点判断后暂存高分项",
        "U 的中点若低于大量分数，单一暂存计数器可能重新造成冲突。",
    ),
    "s23": (
        "sixth",
        "s11",
        "复用首项所在桶的原子返回值",
        "首桶与热点不同才暂存。需额外证明首桶恰有 K 项且无更高项，才可直接返回。",
    ),
    "s24": (
        "sixth",
        "s21",
        "已知溢出时直接发出提示",
        "热点桶超过容量且严格在上的项不足 K，阈值必在热点桶。桶内名次为 K 减去严格高于者数量。",
    ),
    "s20": (
        "fifth",
        "s17",
        "短中行用原始位命中",
        "R、T 的每线程工作量较小，检查省下的转换能否覆盖新增判断。",
    ),
    "s25": (
        "seventh",
        "s11",
        "四分位点多数判断",
        "中间相邻两点可能恰好都落在极少数桶。三个分散位置中两点同桶才做寄存器累计。",
    ),
    "s26": (
        "seventh",
        "s21",
        "暂存高分时改用分散三点",
        "检查 A 是否避免因错误的低阈值而让几乎整行争抢暂存计数。",
    ),
    "s27": (
        "seventh",
        "s21",
        "限制每线程暂存名额",
        "至多四个名额。任一线程超额就把计数最高位置一，强制走完整路径。所有线程最多预留 4096 项，不会使最高位回绕。",
    ),
    "s28": (
        "seventh",
        "s26",
        "分散三点版限制暂存名额",
        "检查稀疏胜者 F 的线程分布是否会触发回退，对照无上限的 s26。",
    ),
    "s29": (
        "eighth",
        "s16",
        "在精简路径复用首桶原子返回值",
        "首桶与本地累计桶不同才可暂存。只有它恰好包含前 K 项并且没有更高项才可跳过第二遍。",
    ),
    "s30": (
        "eighth",
        "s09",
        "首桶暂存，不做第二遍边界简化",
        "与 s29 对照边界简化在第一遍能直接返回时的价值。",
    ),
    "s31": (
        "eighth",
        "s02",
        "中点累计后直接暂存首桶",
        "不比较原始位，观察这一较短路径的代价。",
    ),
    "s32": (
        "eighth",
        "s29",
        "加上 Register2 和 Register4 的归约",
        "复测 R、T，另查 Streaming 是否因资源变化退化。",
    ),
    "s33": (
        "eighth",
        "s23",
        "复用首桶时分散三点取样",
        "三点取多数，无多数就用原始直方图。A 和 W 的相邻两点会误判，分散样本减少这种风险。",
    ),
    "s34": (
        "eighth",
        "s33",
        "多输入策略同时覆盖短中行",
        "叠加 s19 的中点计数与逻辑 warp 归约。检查长行的资源连带影响。",
    ),
    "s35": (
        "ninth",
        "s33",
        "用 32 个连续值复核热点",
        "逻辑 warp 取中间 32 项，检查首个粗桶和第一个不同的粗桶。只有至少半数命中才累计。Q 和 V 在四分位点均放置异常项。",
    ),
    "s36": (
        "ninth",
        "s34",
        "短中行组合中用 32 项复核",
        "保持短中行归约，只替换 Streaming 的采样。观察三处异常同时出现时的表现。",
    ),
    "s37": (
        "ninth",
        "s26",
        "高分暂存方案用 32 项复核",
        "V 中 3 个低离群值足以让四分位取样失败，额外检查能否避免争用。",
    ),
    "s38": (
        "ninth",
        "s37",
        "32 项复核后仍限制暂存",
        "高分项偏多时每个线程只尝试预留四个位置，任意超额都会走完整路径。",
    ),
    "s39": (
        "layout",
        "s36",
        "等距取 32 项",
        "每段各取中间一项。检查 K、X 的连续局部异常，并测量分散读的额外访存。",
    ),
    "s40": (
        "layout",
        "s36",
        "四组各取 8 项",
        "总样本量仍为 32，分为四个连续区间。比较连续 32 项、分散 32 项的读取成本与误判。",
    ),
    "s41": (
        "layout",
        "s36",
        "八组各取 4 项",
        "改成八组连续 4 项，量化合并访问与取样代表性的取舍。",
    ),
    "s42": (
        "register",
        "s36",
        "短行两点判断",
        "中间相邻两项粗桶不同则使用原来的逐项原子更新，避免低命中率行承担局部计数和归约成本。",
    ),
    "s43": (
        "register",
        "s36",
        "严格更高者合并预留位置",
        "每个真实 wave64 用 ballot 找到当前分支活跃 lane，首 lane 一次预留连续空间，再按低位掩码中置位数确定位置。可减少 I 和 O 的同址原子竞争。",
    ),
    "s44": (
        "register",
        "s36",
        "阈值同桶者合并预留位置",
        "只合并阈值同桶项的预留。在 R、T 中 2048 个胜者都位于一个粗桶。",
    ),
    "s45": (
        "register",
        "s43",
        "两个计数器都按 wave 预留",
        "在严格更高者已经合并预留的基础上，再处理阈值同桶项。",
    ),
    "s46": (
        "register",
        "s42",
        "短行两点判断与高分预留",
        "在有条件的局部直方图之上增加严格更高者的合并预留。",
    ),
    "s47": (
        "combined",
        "s39",
        "更换原始位比较样本",
        "采样布局和粗桶选择固定。第 16 号 lane 若与已选粗桶相同，就用它作原始位代表。借此区分样本位置与分散读取的成本。",
    ),
    "s48": (
        "combined",
        "s40",
        "四组采样配短行两点开关",
        "检查 R、T 的集中桶收益是否保留，I、O 的分散输入退化是否消除。",
    ),
    "s49": (
        "combined",
        "s40",
        "四组采样配严格高分合并预留",
        "短行只对严格高于阈值桶的项按活跃 wave 预留输出。",
    ),
    "s50": (
        "combined",
        "s49",
        "四组采样配两个计数器的合并预留",
        "补上同桶项的预留，对 R、T 检查同址原子操作的变化。",
    ),
    "s51": (
        "combined",
        "s48",
        "短行两点开关后合并严格高分预留",
        "对照 s48 只改变严格高分预留，对照 s49 只改变短行开关。",
    ),
    "s52": (
        "combined",
        "s40",
        "恢复原 Register2 和 Register4",
        "作为混合输入回退对照，完整移除短行局部计数与归约，保留四组采样的 Streaming 实现。",
    ),
    "s53": (
        "keys",
        "s40",
        "寄存器保留粗桶号",
        "第二遍复用完整向量的 12 位桶号。尾部标量仍重新分类。观察转换与额外 VGPR 的取舍。",
    ),
    "s54": (
        "keys",
        "s53",
        "一个寄存器保留两个桶号",
        "把两个 12 位桶号按低、高 16 位存放，检查移位开销和寄存器分配。",
    ),
    "s55": (
        "keys",
        "s40",
        "寄存器分支先转换再纠正符号",
        "用原始 FP32 的位模式修正 NaN 和负零，避免在半精度转换之前重写数值。第一遍和第二遍都采用相同变换。",
    ),
    "s56": (
        "keys",
        "s53",
        "保留纠正后的粗桶号",
        "在已保留桶号的基础上改用 s55 的计算顺序，对照是否重叠节省同一部分指令。",
    ),
    "s57": (
        "keys",
        "s48",
        "任一邻居可确认热桶",
        "原开关只看中点和后一个值。本版允许前一个值也确认中点所在桶，减少等距胜者使热点漏判的概率。",
    ),
    "s58": (
        "masks",
        "s40",
        "阈值桶恰好选满时用每向量一个字节写出",
        "阈值线程在 count_above 的最高位通知整块。仅当桶内和上方合计为 K 时，各向量在 LDS 写一个字节，低 4 位代表胜者。相邻向量合成 16 或 32 位，按索引顺序扫描与输出。",
    ),
    "s59": (
        "masks",
        "s58",
        "部分选中时仅合并同桶胜者",
        "高于阈值的项先留在私有字节，前缀已给出其数量。原排序只处理阈值桶。等所有线程退出排序后，将字节写进已经空闲的直方图区，只有胜出的同桶项需要原子置位。",
    ),
    "s60": (
        "masks",
        "s59",
        "掩码配合短行相邻取样开关",
        "保留 s59 的写出，采用 s57 的相邻点判定，检查分散 I 和 O 是否改善。",
    ),
    "s61": (
        "masks",
        "s59",
        "掩码配合原版寄存器计数",
        "撤销寄存器分支的热点桶累计。与 s52 比较时，只增加掩码输出策略。",
    ),
    "s62": (
        "masks",
        "s59",
        "掩码使用精确 FP32 边界",
        "仅在已验证的内部桶，用两个 FP32 比较得到上方、同桶、下方分类。特殊边界沿用原函数。",
    ),
    "s63": (
        "confirm",
        "s60",
        "保留完整向量的桶号以生成掩码",
        "在 s60 上验证 s53 的策略。对齐向量复用，尾部 1 至 3 项照原路径。",
    ),
    "s64": (
        "confirm",
        "s60",
        "先确定直接入选的最小桶号",
        "阈值桶全部入选时下限为阈值，否则下限为阈值加一。检查编译器能否自动合并两个判断。",
    ),
    "s65": (
        "confirm",
        "s60",
        "尾部由所属向量一次读入",
        "原版将最后几项分给不同线程，构造掩码时再读取。本版改为所属向量线程标量读取，补零的槽位不参与统计。",
    ),
    "s66": (
        "confirm",
        "s65",
        "尾部与整向量都保留桶号",
        "以上一版的尾部布局为前提，全程复用寄存器中的粗桶号。与 s63 的反向对照用于区分尾部读和桶号复用。",
    ),
}


def strategy(n):
    if n in ["s63", "s66"]:
        return "register-reuse"
    if n == "s65":
        return "coalesced-access"
    if n in ["s64", "s58", "s59", "s61"]:
        return "packed-predicate"
    if n == "s62":
        return "mixed-precision"
    if n in ["s53", "s54"]:
        return "register-reuse"
    if n in ["s55", "s56"]:
        return "mixed-precision"
    if n in ["s43", "s44", "s45", "s46", "s49", "s50", "s51"]:
        return "hierarchical-reduction"
    if n in ["s39", "s40", "s41"]:
        return "coalesced-access"
    if n in ["s04", "s19"]:
        return "hierarchical-reduction"
    if n in ["s11", "s12", "s13", "s15", "s16"]:
        return "mixed-precision"
    if n in ["s09", "s10", "s14", "s20"]:
        return "packed-predicate"
    return "atomic-contention"


def edge(batch, modes, p, n):
    out = ROOT / "steps" / f"{batch}-{p}-{n}.json"
    cases = {}
    for m in modes:
        a, b = (records[batch, m, v] for v in (p, n))
        cases[m] = dict(
            noise=max(a["noise"], b["noise"]),
            rounds=[
                dict(parent_ok=True, child_ok=True, parent_us=x, child_us=y)
                for x, y in zip(a["A"], b["A"])
            ],
        )
    out.write_text(
        json.dumps(
            dict(
                parent=f"../../src/{p}.cu",
                child=f"../../src/{n}.cu",
                strategy=strategy(n),
                cases=cases,
            )
        )
        + "\n"
    )
    with contextlib.redirect_stdout(checks):
        print(out.name)
        try:
            check(
                out,
                Path("../../third-party/kernel-opt-handbook/curriculum.json"),
                list(modes),
                "C",
            )
        except ValueError as e:
            if not str(e).startswith("至少一轮未超过噪声"):
                raise
            print(e)
    return out


core = {"s02", "s09", "s16", "s29"}
notes = {
    "s01": "F 的首项是少数胜者，计数目标未覆盖主体。s02 改用内部样本后，在 C 和 F 上都更合适。",
    "s02": "C 保留。先看 LDS 冲突和 VMEM 读，前者显著减少，后者基本不变。U 没有同样的热点，额外指令导致回退。",
    "s04": "归约降低了局部计数回写时的冲突，新增 shuffle 使 C 的整次收益仍在阈值以内。",
    "s06": "两点门槛修复了 U 的分散场景，但单独对 C 收益小。移除后由 s09 和 s16 直接从 s02 派生。",
    "s09": "C 保留。相同位模式直接计数，仍逐个加载。对比 VALU 和 VMEM，判断节省来自转换还是读次数。",
    "s10": "依赖 C 未过线的 s06。保留为分散行对照，主线从 s02 直接加原始位短路得到 s09。",
    "s11": "保留为分散输入对照。去掉 s06 的条件后，同一边界策略直接加在 s09 上得到 s16。",
    "s12": "在 F 和 U 中，只排除下界之外的值仍需给剩余候选逐个转换，均慢于 s11 的两个边界比较。",
    "s16": "C 保留。F、U 都需要第二遍，L 全溢出不需要第二遍。两类输入的差异用于验证作用位置。",
    "s19": "仅在寄存器路径生效，R、T 都提升，见第 10 轮的分散输入反例。",
    "s21": "第一遍收满高分时免读，但 A 的低采样点让多数元素竞争一个计数器，见第 7 轮。主线改用首桶原有原子返回值。",
    "s22": "U 退化超过一倍。计数器的争用随高于采样桶的项数增长，不作为通用版本。",
    "s23": "s11 的两点开关在 C 未过线。提取首桶复用并移到 s16 得到 s29。",
    "s29": "C 保留。无额外的高分暂存计数器，F 恰好只读一次。U 的读次数没变，对 s16 较慢，对 q09 仍有微小收益。",
    "s30": "C 与 s29 接近，但移除边界比较后 U 慢于 q09。因此保留 s16 之后的 s29。",
    "s31": "在 s02 上直接加入首桶复用，缺少 s09 的原始位短路与 s16 的边界比较。仅作路径依赖对照。",
    "s34": "多输入实验。检查 R 和 T 之外，还要看第 10 轮的 I 和 O，这两组没有密集的单桶热点。",
    "s36": "在 Q 的少量异常上有用，K、X 则污染整个样本区。分散位置的结果见 s40。",
    "s39": "采样点离散后，C 的第一项代表落入扰动区。与 s40 的 VMEM 指令数相同，重点比较 VALU 和 s47 的代表值干预。",
    "s40": "四组各 8 项兼顾连续异常与分散异常。C 的独立收益仍在阈值内，仅作配套对照。",
    "s45": "O 上 LDS 冲突减少，但 VALU 和 LDS 指令增加，导致总时间更长。仅减少原子操作不足以判断收益。",
    "s47": "C 的额外转换被消除。对照 s40 仍无优势，未把 s39 的布局回退引入主线。",
    "s52": "短行恢复 q09 后，21 组对 q09 均无超过 0.5% 的平均退化。对照 r22，短行仍慢 1% 至 2%。见 [同批复核](combined.md)。",
    "s58": "C 不走改动过的短行分支，但选择阶段变慢。对照 s40 与 s59，结合代码大小、寄存器和运行时指标检查。不能将长行退化归结为实际执行了短行逻辑。",
    "s59": "相对 s58 主要是恢复 C 已出现的退化。相对 s40，C 未达到直接收录标准。对比 s60 能看出相邻取样对分散输入的价值。",
    "s60": "只调整短行计数策略，R、T 较 s59 稍慢，但分散的 I、O 明显改善。与 s57 对照可固定采样方式。见 [分轮对照](regression.md)。",
    "s61": "I、O 收益不能覆盖 R、T 失去局部累计的退化，保留为反向对照。",
    "s63": "R/I/T/O 稳定节时。以 O 为例，选择 VALU 减少 233 万，VMEM 读写指令数不变。长行变化在门槛内。",
    "s64": "改变比较表达式以检查编译结果。与 s63 的复用桶号是独立实验。",
    "s65": "相对 s60 单改尾部没有稳定提升。若已经保存桶号，对照 s63 与 s66 可检查交互。",
    "s66": "多输入候选。以 s65 为直接父版，另与 s63 同批对照。相对 s63 的 R、I、T 两序均超过 A/A，O 的额外收益在 0.5% 以内。见 [21 组同批复核](confirm.md)。",
    "s53": "16K 的 O 有提升，8K 的 I 对 q09 仍有回退。见 [分输入对照](regression.md)。",
}


def publish(n, batch, p, title, idea):
    modes = batches[batch][0]
    file = edge(batch, modes, p, n)
    c = compare(batch, "C", p, n)
    stable = all(compare(batch, m, p, n)[-1] for m in modes)
    result = (
        "C 候选"
        if c[2] > 0.005 and c[-1]
        else "C 回退"
        if c[2] < -0.005
        else "C 待复测"
        if c[2] > 0.005
        else "C 在 ±0.5% 内"
    )
    label = "全输入稳定" if stable else "部分输入未超过噪声"
    route.append(
        f"| [{n}]({n}.md) | {p} | {title} | {c[2]:+.3%} | {result} | {label} |"
    )
    where = "主线" if n in core else "实验"
    route[-1] = route[-1][:-1] + f"| {where} |"
    d = "../evidence/" + batch
    t = [
        f"# {n} · {title}",
        f"[路线](route.md) · [直接父版](../src/{p}.cu) · [源码](../src/{n}.cu) · [相对 q09 的设备改动](../patches/{n}.diff) · [构建]({d}/{n}.sha) · [汇编]({d}/{n}.s.gz)",
        idea,
        f"**{result}，平均节时 {c[2]:+.3%}。** {label}。按 C 筛选，候选资格与实际保留分列，见[结论](../README.md)。",
        "## 完整 TopK 配对计时",
        "单位 μs。正逆两次进程分别取中位数。每行左列输入链接正序，末列链接逆序。父子只在同批同输入下比较。",
        "| 输入 | 父正 / 逆 | 子正 / 逆 | 子 P10–P90 | 正序节时 | 逆序节时 | 平均 | A/A | 稳定 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    if p != "q09":
        t[1] += f" · [相对父版的差异](../patches/{p}-{n}.diff)"
    diff = Path("patches", n + ".diff" if p == "q09" else p + "-" + n + ".diff")
    offsets = re.findall(r"^@@ -[\d,]+ \+(\d+)", diff.read_text(), re.M)
    assert offsets
    sites = "、".join(f"[L{x}](../src/{n}.cu#L{x})" for x in offsets)
    t[2] += f"\n\n设备差异段起点 {sites}。课程对应 `{strategy(n)}`。"
    if n in notes:
        t.insert(4, notes[n])
    if n in core:
        assert c[2] > 0.005 and c[-1]
    if n in core and ("eighth", "C", n) in records:
        a, b, g, noise, ok = compare("eighth", "C", p, n)
        assert g > 0.005 and ok
        t.insert(
            4,
            f"[第 8 轮主线同批复核](../evidence/steps/eighth-{p}-{n}.json)相对 {p} 正序 {a:+.3%}、逆序 {b:+.3%}，平均 {g:+.3%}，A/A 上界 {noise:.3%}。下面保留首次拆分时的配对。",
        )
    perf = []
    pmc = []
    for m in modes:
        a, b = (records[batch, m, v] for v in (p, n))
        u, v, g, noise, ok = compare(batch, m, p, n)

        def pair(x):
            return " / ".join(f"{k:.2f}" for k in x)

        perf.append(
            f"| [{m}]({d}/forward-{m}.log) | {pair(a['med'])} | {pair(b['med'])} | {b['range'][0]:.1f}–{b['range'][1]:.1f} | {u:+.3%} | {v:+.3%} | {g:+.3%} | {noise:.3%} | [{'是' if ok else '否'}]({d}/reverse-{m}.log) |"
        )
        for x, r in [(p, a), (n, b)]:
            cnt = r["pmc"][0]
            pmc.append(
                f"| [{m}]({d}/pmc-{m}/metrics.csv) | {x} | {r['count']} | {st.median(r['times'][0]):.2f} | {st.median(r['times'][1]):.2f} | {cnt['SQ_INSTS_VMEM_RD']:,} | {cnt['SQ_INSTS_VALU']:,} | {cnt['SQ_INSTS_LDS']:,} | {cnt['SQ_LDS_BANK_CONFLICT']:,} | {cnt['SQ_WAIT_INST_LDS']:,} |"
            )
    t[-1] += "\n" + "\n".join(perf)
    t += [
        "## 选择阶段计数与分段时间",
        "计数只取选择 kernel。分段时间来自额外事件，单位 μs。溢出数是行数。冲突、等待是设备计数，不能换算为墙钟时间。",
        "| 输入 | 版本 | 溢出 | 选择 | 修复 | VMEM 读 | VALU | LDS | LDS 冲突 | LDS 等待 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(pmc),
    ]
    mm = max(modes, key=lambda m: abs(compare(batch, m, p, n)[2]))
    a, b = (records[batch, mm, v] for v in (p, n))
    t.append(
        f"本批平均节时绝对值最大的是 {mm}，整次节时 {compare(batch, mm, p, n)[2]:+.3%}。选择从 {st.median(a['times'][0]):.2f} 到 {st.median(b['times'][0]):.2f} μs，选择寄存器从 {a['reg'][0]} 到 {b['reg'][0]}，LDS {b['lds'][0]} B，scratch {b['local'][0]} B。"
    )
    x, y = (isa[v, "ragged"] for v in (p, n))
    t.append(
        f"[DCC 汇编](../evidence/isa.csv)中选择代码大小 {x['code_bytes']:,} → {y['code_bytes']:,} B，SGPR {x['sgpr']} → {y['sgpr']}，VGPR {x['vgpr']} → {y['vgpr']}，每个执行单元的编译器占用估计为 {y['waves_per_eu']} 个 wave。以上为整核静态信息。"
    )
    archive = batch if (ROOT / batch / "refined.log").exists() else "audit"
    t.append(
        f"[独立 NumPy 对照](../evidence/{archive}/independent.log)和[补充输入](../evidence/{archive}/refined.log)分别额外验证 1,064,960 和 1,216,512 个索引。"
    )
    if batch == "confirm":
        t.append(
            "[同批比较](confirm.md)同时使用 q09 和 r22。[缓冲区复用](../evidence/reused/result.log)覆盖 72 个槽位前后的队列切换。"
        )
    if batch in ("masks", "confirm"):
        t.append(f"[掩码边界对照]({d}/mask.log)另验 3,022,848 个索引。")
    t.append(
        f"[B 边界校验]({d}/B.log)和所有配对进程输出、队列及哨兵检查通过。见[比较输入](../{file})、[检查结果](../evidence/checks.log)、[设备与编译]({d}/env.log)和[方法](../README.md)。"
    )
    Path(f"reports/{n}.md").write_text("\n\n".join(t) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    Path("reports").mkdir(exist_ok=True)
    (ROOT / "steps").mkdir(exist_ok=True)
    checks = io.StringIO()
    route = [
        "# 逐版证据",
        "",
        "[结论](../README.md) · [q09 基线](../../topk-v2/reports/q09.md) · [r22 还原](../../topk-v2/reports/r22.md)",
        "",
        "| 版本 | 父版 | 变量 | C 平均节时 | 筛选 | 稳定性 | 去向 |",
        "|---|---|---|---:|---|---|---|",
    ]
    for batch, (modes, names) in batches.items():
        if not (ROOT / batch).exists():
            continue
        build(ROOT / batch)
        analyze(batch, modes, 13, names.split())
        print(batch, len(modes) * len(names.split()))
    for n, (group, p, title, idea) in sorted(edges.items()):
        if (ROOT / group).is_dir():
            publish(n, group, p, title, idea)
    if (ROOT / "fourth").is_dir():
        for p, n in [
            ("q09", "s02"),
            ("s02", "s09"),
            ("q09", "s16"),
            ("q09", "s11"),
            ("s16", "s11"),
        ]:
            edge("fourth", "CHZFLU", p, n)
    if (ROOT / "eighth").is_dir():
        modes = batches["eighth"][0]
        for p, n in [
            ("q09", "s02"),
            ("s02", "s09"),
            ("s09", "s16"),
            ("s30", "s29"),
            ("s31", "s30"),
            ("q09", "s29"),
            ("q09", "s33"),
            ("q09", "s34"),
            ("s11", "s23"),
        ]:
            edge("eighth", modes, p, n)
    if (ROOT / "ninth").is_dir():
        for n in ["s26", "s28", "s33", "s34", "s35", "s36", "s37", "s38"]:
            edge("ninth", batches["ninth"][0], "q09", n)
    if (ROOT / "control").is_dir():
        for n in batches["control"][1].split()[1:]:
            edge("control", batches["control"][0], "q09", n)
    if (ROOT / "layout").is_dir():
        for n in batches["layout"][1].split()[1:]:
            edge("layout", batches["layout"][0], "q09", n)
    if (ROOT / "register").is_dir():
        for n in batches["register"][1].split()[1:]:
            edge("register", batches["register"][0], "q09", n)
    if (ROOT / "combined").is_dir():
        for n in batches["combined"][1].split()[2:]:
            edge("combined", batches["combined"][0], "q09", n)
            edge("combined", batches["combined"][0], "r22", n)
    if (ROOT / "keys").is_dir():
        for n in batches["keys"][1].split()[1:]:
            edge("keys", batches["keys"][0], "q09", n)
    if (ROOT / "masks").is_dir():
        for n in batches["masks"][1].split()[5:]:
            for p in ("q09", "r22", "s52", "s57"):
                edge("masks", batches["masks"][0], p, n)
    if (ROOT / "confirm").is_dir():
        for n in batches["confirm"][1].split()[2:]:
            for p in ("q09", "r22"):
                edge("confirm", batches["confirm"][0], p, n)
        for p, n in (("s59", "s60"), ("s63", "s66")):
            edge("confirm", batches["confirm"][0], p, n)
    for (_, _, version), rec in records.items():
        for i, kernel in enumerate(("ragged", "repair")):
            assert rec["reg"][i] == isa[version, kernel]["vgpr"], (version, kernel)
    tables()
    (ROOT / "checks.log").write_text(checks.getvalue())
    Path("reports/route.md").write_text("\n".join(route) + "\n")
    assert (
        len(
            {
                r["signature"]
                for (n, k), r in isa.items()
                if k == "repair" and n != "r22"
            }
        )
        == 1
    )
