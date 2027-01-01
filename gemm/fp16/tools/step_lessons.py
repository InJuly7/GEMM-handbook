"""Single-variable rechecks and the one measured two-variable follow-up."""
from lineage import HISTORY, MAINLINE
from step_trials import DATA, IDS, duration, evaluate

FOLLOW = {
    "p08_pad_b": ("screen", ("x", "a", "b", "l")),
    "async_a": ("followup", ("xa", "la", "ab")),
    "matrix_b_async_a": ("followup", ("xla", "lab")),
    "wgmma_wide": ("screen", ("ss",)),
}

XOR = ("置换 A 的共享地址", "共享读冲突 {conflict} 百万次, 短依赖占 {short}.",
       "A 的共享行距可能造成 bank 竞争. 列置换可分散相邻行的起始 bank.",
       "在 A 写入与矩阵加载时使用相同的 XOR 映射, 保持 16 B 对齐, 检查地址计算和寄存器代价.",
       ("conflict", "short", "reg", "occupancy", "hm"))
LOAD = ("B 转置矩阵加载", "普通共享读 {shared} 百万条, 每线程 {reg} 个寄存器.",
        "B 片段由多次标量读拼装. 一次转置矩阵加载可直接交付两个寄存器.",
        "将 B 片段改由 ldmatrix.trans 加载, 观察指令减少能否抵消驻留率损失.",
        ("shared", "指令", "reg", "occupancy", "hm"))
COPY = ("只改变 B 的搬运", "普通全局读 {ldg} 百万条, 长依赖占 {long}.",
        "B 仍由寄存器转入共享内存. 让硬件直接拷贝可缩短依赖链.",
        "仅将 B 的两个 16 B 向量改为 cp.async.ca, 每 K32 提交并等待一组, 检查同步开销.",
        ("ldg", "ca", "long", "barrier", "hm"))
OPTIONS = {
    "x": XOR, "xa": XOR, "xla": XOR, "l": LOAD, "la": LOAD,
    "b": COPY, "ab": COPY, "lab": COPY,
    "a": ("只改变 A 的搬运", "普通共享写 {stshared} 百万条, 异步拷贝 {ca} 百万条.",
          "A 的连续 16 B 数据不需在寄存器内变换. 直接入共享内存可省去显式读写.",
          "仅为 A 发 cp.async.ca, B 仍同步加载, 在消费前提交并等待, 核对屏障代价.",
          ("ldg", "ca", "stshared", "barrier", "hm")),
    "dual": ("A 的 XOR 与 B 异步搬运", "共享读冲突 {conflict} 百万次, 普通全局读 {ldg} 百万条.",
             "只改 XOR 虽减少冲突却降低驻留率. 只改 B 仍有共享读冲突. 同时调整可能在降低冲突时保持驻留.",
             "置换 A 的共享读写地址, 让 B 与 A 共用异步提交组. 检查驻留率和同步等待.",
             ("conflict", "ca", "ldg", "reg", "occupancy", "barrier", "hm")),
    "ss": ("常驻网格", "SM 活跃周期极差 {spread}, HGMMA 达 {wg}.",
           "每个 CTA 只处理一个输出块, 末轮分配不均. 复用 CTA 可以减少调度次数.",
           "仅将网格从 2048 改为 156, 沿用分块与指令. 检查循环内屏障和尾部不均.",
           ("spread", "wg", "barrier", "reg", "occupancy")),
}


def implementation(tag):
    if tag == "l":
        src = HISTORY["p09_ld_b"]
        return src.stem, "../../experiments/src/intermediate/" + src.name
    for name, key in IDS.items():
        if key == tag:
            src = MAINLINE[name]
            return src.stem, "../" + src.name
    return tag, f"../../experiments/report/steps/{tag}.patch"


def followup(n, metric, labels):
    batch, tags = FOLLOW[n]
    base = IDS[n]
    raw = DATA["counters"]
    values = {key: metric(raw[base], key) for key in labels}
    lines = ["## 2. 贪心优化", "",
             f"本轮有 {len(tags)} 个单项. 基线为 `{MAINLINE[n].stem}`. "
             f"时间取 {batch} 两序合并中位数, 加速比按配对 G 换算. "
             "下表的 NCU 数值均取[本轮补采](../../experiments/report/steps/README.md), PC 占比以全部 PC 样本为分母."]
    if n == "wgmma_wide":
        lines[-1] += " 固定终点的宽分块, 这里只检验调度方式."
    for combo in (False, True):
        if combo:
            if n != "matrix_b_async_a":
                break
            tags = ("dual",)
            lines += ["", "## 3. 协同优化", "", "两个单项均未过线, 直接测量两项组合并分别关闭其中一项."]
        rows = []
        passed = []
        for i, tag in enumerate(tags):
            letter = "A+B" if combo else chr(65+i)
            title, obs, why, how, keys = OPTIONS[tag]
            name, path = implementation(tag)
            lines += ["", f"### {letter}. {title}", "", "**观察** " + obs.format(**values), "",
                      "**分析** " + why, "", "**策略** " + how, "",
                      f"基线 `{MAINLINE[n].stem}` / {letter} `{name}`", "",
                      "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |", "|---|---:|---:|"]
            for key in keys:
                lines.append(f"| {labels[key]} | {values[key]} | {metric(raw[tag], key)} |")
            result, decision = evaluate(batch, base, tag)
            gain = float(result["uniform"][2])
            if decision.startswith("主测提速"):
                passed.append(name)
            rows.append(f"| {letter} | [{name}]({path}) | {duration(batch, tag):.1f} | {1/(1-gain):.3f}x | "
                        f"{gain:+.3%} | {decision.split(',')[0]} |")
        kind = "组合" if combo else "单项"
        lines += ["", f"### {kind}结果", "", f"| {kind} | 实现 | 耗时 (us) | 相对本版加速比 | 节时 | 判定 |",
                  "|---|---|---:|---:|---:|---|", *rows, "",
                  "**选择** " + (f"仅 `{passed[0]}` 通过主测和保护组." if passed else "单项均未通过, 检查组合.")]
    return lines
