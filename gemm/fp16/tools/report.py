"""Build linked reports from accepted logs, raw NCU counters and KDA PC samples."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median

from lineage import LIMIT, path_for, savings

BASE = Path("gemm/fp16")
REPORT = BASE / "reports"
FLOPS = 2 * 4096 * 8192 * 8192 / 1e9
PLAN = json.loads((BASE / "tools/coverage.json").read_text())
UPSTREAM = {
    "leet": "https://github.com/xlite-dev/LeetCUDA/blob/8cf84d6182d7a540ad882f525ff511f04068bca6/kernels/hgemm/mma/swizzle/",
    "humming": "https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/",
}
# label, raw counter(s), divisor
FIELDS = {
    "指令": ("动态 warp 指令 M", "smsp__inst_executed.sum", 1e6),
    "occupancy": ("活跃 warp 占比 %", "sm__warps_active.avg.pct_of_peak_sustained_active", 1),
    "reg": ("寄存器/线程", "launch__registers_per_thread", 1),
    "smem": ("动态共享 KiB/CTA", "launch__shared_mem_per_block_dynamic", 1024),
    "hm": ("HMMA FP16 峰值比 %", "sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed", 1),
    "wg": ("HGMMA FP16 峰值比 %", "sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.avg.pct_of_peak_sustained_elapsed", 1),
    "conflict": ("共享读冲突 M", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 1e6),
    "wconf": ("共享写冲突 M", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", 1e6),
    "ca": ("LDGSTS 经 L1 M", "sm__sass_inst_executed_op_ldgsts_cache_access.sum", 1e6),
    "cg": ("LDGSTS 绕 L1 M", "sm__sass_inst_executed_op_ldgsts_cache_bypass.sum", 1e6),
    "read": ("DRAM 读 GB", "dram__bytes_read.sum", 1e9),
    "l2": ("L2 命中 %", "lts__t_sector_hit_rate.pct", 1),
    "alu": ("ALU 活跃 %", "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    "spread": ("SM 活跃极差 %", "sm__cycles_active.min sm__cycles_active.max", 1),
}
for key, label, op in [
    ("ldg", "普通全局读 M", "global_ld"), ("stg", "普通全局写 M", "global_st"),
    ("shared", "普通共享读 M", "shared_ld"), ("stshared", "普通共享写 M", "shared_st"),
    ("tmal", "TMA 读指令", "tma_ld"), ("tmas", "TMA 写指令", "tma_st"),
    ("red", "TMA 归约指令", "tma_red"),
]:
    FIELDS[key] = (label, f"smsp__sass_inst_executed_op_{op}.sum", 1 if op.startswith("tma") else 1e6)
for key, label, space, ops in [
    ("local", "local 读写扇区", "local", ["ld", "st"]),
    ("atom", "全局原子及归约扇区", "global", ["atom", "red"]),
    ("readsec", "全局读扇区 M", "global", ["ld"]),
    ("writesec", "全局写扇区 M", "global", ["st"]),
]:
    FIELDS[key] = (label, " ".join(f"l1tex__t_sectors_pipe_lsu_mem_{space}_op_{o}.sum" for o in ops),
                   1e6 if key.endswith("sec") else 1)
for key, label, op in [("long", "长依赖", "long_scoreboard"), ("short", "短依赖", "short_scoreboard"),
                       ("math", "计算限流", "math_pipe_throttle"), ("barrier", "屏障", "barrier")]:
    FIELDS[key] = (label + " PC %", f"smsp__pcsamp_warps_issue_stalled_{op} smsp__pcsamp_sample_count", 1)


def value(raw, key):
    label, names, div = FIELDS[key]
    v = [raw[n] for n in names.split()]
    if key == "spread":
        x = (1 - v[0] / v[1]) * 100
    elif "PC %" in label:
        x = v[0] / v[1] * 100
    else:
        x = sum(v) / div
    return f"{x:.4g}" if 0 < x < .01 else f"{x:.3f}".rstrip("0").rstrip(".")


def load(path):
    return json.loads(path.read_text())


def sass(path):
    text = gzip.open(path, "rt").read()
    body, = [s for s in text.split("Function : ") if s.startswith(("_Z4gemm", "_Z7humming", "_Z63hgemm"))]
    ops = Counter(re.findall(r"^\s*/\*\w+\*/\s+(?:@\S+\s+)?(\w+)", body, re.M))
    assert ops, path
    assert "/* 0x" in body
    return "、".join(f"{k} ×{ops[k]}" for k in sorted(ops)
                    if k.startswith(("LDG", "STG", "LDSM", "HMMA", "HGMMA", "SHFL", "UTMA", "RED", "ATOM", "HFMA2", "SETMAXNREG", "USETMAXREG"))), re.findall(r"/\* (0x\w+) \*/", body)


def line(track, name, parent):
    def lines(n):
        return path_for(track, n).read_text().splitlines()
    s = lines(name)
    anchors = {
        "m01_flat": "const unsigned src =", "m07_ss": "wgmma.mma_async.sync.aligned.",
        "m08_stream": "num_slice_iters = scheduler.slice_iters",
        "h00_mma": "using ProducerPipeline =", "h04_wgmma": "using Ctx = KernelContext",
        "s01_permute": "using Ctx = KernelContext", "s00a_store": "struct PlainColumns",
        "h12_stream": "using Epilogue =", "h11a_atomic": "atomic_reduce_add_f162<",
        "x01_plain_a": "struct Alternative", "x02_plain_c": "uint32_t col1 =",
        "l07_mma": "HMMA16816(acc", "l08_ld_a": "LDMATRIX_X4(ra",
        "l09_ld_b": "LDMATRIX_X2_T(rb", "l12_async_a": "CP_ASYNC_CA(uint32_t",
        "l14_cg_a": "CP_ASYNC_CG(uint32_t", "l16_hint_a": "CP_ASYNC_CG_L2_128B(uint32_t",
        "h09_roles": "if (ctx.is_load_thread()) {",
    }
    if track == "leet":
        marker = {"mma": "HMMA16816(acc", "ld-a": "LDMATRIX_X4(ra", "ld-b": "LDMATRIX_X2_T(rb",
                  "pad-b": "LDB = 136", "xor-a": "physical = ak ^", "async-a": "to_shared(ad)), as, 16);",
                  "async-b": "to_shared(bd)), bs, 16);", "lookahead": "for (int i = STAGES - 1; i < tiles;",
                  "next-a": "read_a(0, 0);", "next-b": "read_b(0, 0);", "wait1": "CP_ASYNC_WAIT_GROUP(1);"}
        point = PLAN[track][name]["point"].removeprefix("control-")
        if point in marker:
            anchors[name] = marker[point]
        elif point.startswith("remove-ld-b"):
            anchors[name] = "rb[j][h] = __half_as_ushort"
        elif point == "remove-lookahead":
            anchors[name] = "load_tile(k, stage);"
    if name in anchors:
        return next(i for i, t in enumerate(s, 1) if anchors[name] in t)
    if parent == "-":
        return next(i for i, t in enumerate(s, 1) if t.startswith("__global__"))
    diff = SequenceMatcher(None, lines(parent), s, autojunk=False)
    for op, _, _, a, b in diff.get_opcodes():
        if op != "equal" and a > 5:
            return a + 1
    raise ValueError(name)


def decision(row):
    if "passed" not in row:
        return "原版参照" if row["strategy"] == "reference" else "起点"
    return "稳定加速" if row["passed"] else "未稳定加速"


def compare(case):
    return [float(value) for value in savings(case)]


def gains(edge):
    return " / ".join(f"{v:+.2%}" for v in compare(edge["uniform"]))


def link(n):
    return f"[{n}]({n}.md)" if n != "-" else "—"


def build(track, root):
    d = root / track
    plan = PLAN[track]
    rows = load(d / "summary.json")
    coverage = load(d / "kda/coverage.json")
    assert plan.keys() == rows.keys() == coverage.keys()
    edges, metrics, asm, loc = {}, {}, {}, {}
    performance = track in ("leet", "humming")
    if performance:
        endpoint = [n for n in plan if plan[n]["group"] == "mainline"][-1]
    else:
        endpoint = "l_ref" if track == "leet_experiments" else "h12_stream"
    family = {"leet": "LeetCUDA", "leet_experiments": "LeetCUDA 原版还原实验",
              "humming": "Humming", "experiments": "Humming 原版还原实验"}[track]
    for n, row in rows.items():
        if row["parent"] != "-":
            edges[n] = load(d / f"{n}.json")["cases"]
        metrics[n] = {x["name"]: x["value"] for x in load(d / "kda" / f"metrics_all_{n}.json")}
        asm[n] = sass(d / n / "sass.gz")
        loc[n] = line(track, n, row["parent"])

    def source(n):
        return f"../{path_for(track, n).relative_to(BASE)}#L{loc[n]}"

    def signal(n, k):
        return f"{FIELDS[k][0]} 为 {value(metrics[n], k)}"

    def delta(a, b):
        return "，".join(f"{FIELDS[k][0]} 从 {value(metrics[a], k)} 到 {value(metrics[b], k)}"
                        for k in plan[b]["signals"])

    index = [f"# {family} · FP16 单项实验", "", "[结论和方法](../README.md) · [指标口径](metrics.md)", "",
             "点击版本看父子两轮数据、反汇编和下一步。正数表示节时。两组输入各两轮都超过 A/A 噪声才标稳定加速。", "",
             "| 版本 | 直接父版 | 单项变化 | 随机 ms | 正序 / 逆序节时 | 判定 |",
             "|---|---|---|---:|---:|---|"]
    if performance:
        index[-2] = index[-2].replace("判定 |", "平均节时 | 去向 | 判定 |")
        index[-1] += "---|---|"
    index_header = index[-2:]
    if track == "humming":
        index[2:2] = [
            "**主线只读 m00 → m08。** 每一步都从上一行派生。对照和 [原版还原实验](experiments.md) 独立保留。",
            "", "区间判断采用两轮随机输入节时的算术平均值，含 ±0.5% 边界。稳定加速另按两组输入的 A/A 噪声判定。"
            "三级流水和常驻网格的保留证据见[主线说明](../humming/README.md)。", "", "## 性能主线", ""]
    elif track == "leet":
        index[2:2] = [
            f"**主线只读 p00 → {endpoint}。** 每一版只继承上一行。另见[筛选依据](../leet/README.md)与[旧版还原实验](leet_experiments.md)。",
            "", "按正逆两轮随机节时的未舍入均值筛选，±0.5% 含边界。稳定加速另看两种输入各两轮是否均超过 A/A 噪声。", "",
            "## 性能主线", ""]
    elif track == "leet_experiments":
        index[2:2] = ["**35 个旧版实验保留原依赖和原始采样。** [返回性能主线](leet.md)", ""]
    elif track == "experiments":
        index[2:2] = ["**这 35 个文件保留旧版依赖，仅用于原版覆盖与对照。** [返回性能主线](humming.md)", ""]
    controls_started = False
    for n, row in rows.items():
        spec, raw = plan[n], metrics[n]
        p, title = row["parent"], row["title"]
        children = [m for m, info in plan.items() if info["parent"] == n]
        if n == "l13_async_b":
            children.reverse()
        random = row["uniform"]
        perf = gains(edges[n]) if n in edges else "—"
        if performance and spec["group"] == "controls" and not controls_started:
            controls_started = True
            index += ["", "## 独立消融实验", "", "以下对照仅从指定父版分出，不参与后续主线。", "", *index_header]
        index.append(f"| {link(n)} | {link(p)} | [{title}]({source(n)}) | {random['ms']:.4f} | {perf} | {decision(row)} |")
        if performance:
            saving = f"{mean(compare(edges[n]['uniform'])):+.3%}" if n in edges else "—"
            selection = {"p09_ld_b": "异步搬运协同", "p13_slots": "双槽依赖", "p14_pingpong": "A 预取协同",
                         "m02_ring": "三级依赖", "m04_persistent": "WGMMA 协同", "m05_cta": "分块依赖"}.get(
                n, "主线" if spec["group"] == "mainline" else "对照")
            index[-1] = index[-1].rsplit(" | ", 1)[0] + f" | {saving} | {selection} | {decision(row)} |"
        upstream = UPSTREAM["leet" if track.startswith("leet") else "humming"] + spec["source"].replace(":", "#L")
        page = [f"# {family} · {n}", "", f"**{title}**", "",
                f"[路线表]({track}.md) · [本版代码]({source(n)}) · [对应上游位置]({upstream}) · [测试口径](../README.md)", "",
                f"**{decision(row)}**　随机输入 {random['ms']:.4f} ms，{FLOPS / random['ms']:.2f} TFLOP/s。"]
        if performance:
            label = "性能主线" if spec["group"] == "mainline" else "消融实验"
            page += ["", f"**{label}**　[对应的旧版实验]({spec['origin']}.md) 仅供核对策略。"]
            if n in edges:
                avg = mean(compare(edges[n]["uniform"]))
                status = "在 ±0.5% 内" if abs(mean(savings(edges[n]["uniform"]))) <= LIMIT else "在 ±0.5% 外"
                page.append(f"随机两轮平均节时 {avg:+.3%}，{status}。")
                if n in ("p09_ld_b", "p13_slots", "p14_pingpong"):
                    page.append("[流水依赖与反向消融](../leet/README.md)")
                if n in ("m02_ring", "m04_persistent", "m05_cta"):
                    page.append("[保留的依赖与对照证据](../humming/README.md)")
        if track == "leet" and "LDGSTS" in asm[n][0]:
            text = gzip.open(d / n / "sass.gz", "rt").read()
            opcodes = sorted(set(re.findall(r"\bLDGSTS[.A-Z0-9]+", text)))
            page += ["", "异步搬运指令为 " + "、".join(f"`{op}`" for op in opcodes) + "。"]
            if any("LTC128B" in op for op in opcodes):
                page.append("源码没有显式 L2 提示，编译产物带有 `LTC128B`。若父版没有该修饰，差异不能全部归于源码里的预取。")
        if n in edges:
            page.extend(["", f"与直接父版 {link(p)} 配对的随机节时为 {perf}。{delta(p, n)}。"])
            if asm[p][1] == asm[n][1]:
                page.append("目标函数的 SASS 指令编码相同，源码差异未产生可区分的机器指令。网格大小由启动端指定，须另看 CTA 数。")
        page += ["", f"策略 `{row['strategy']}`，实验项 `{spec['point']}`。{spec['mechanism']}。"]
        if children:
            page += ["", "## 建议的优化方向", ""]
            for m in children:
                a, b = plan[m]["signals"]
                kind = "对照实验 · " if plan[m].get("group") == "controls" else ""
                reference = (f"同线参照 {link(endpoint)} 分别为 {value(metrics[endpoint], a)} 和 "
                             f"{value(metrics[endpoint], b)}。" if n != endpoint else "以本版为基准做反向消融。")
                page += [f"### {kind}{rows[m]['title']}", "",
                         f"**本版指标**　{signal(n, a)}，{signal(n, b)}。{reference}", "",
                         f"**改哪里**　[只改这一项]({source(m)})。{plan[m]['mechanism']}。", "",
                         "**验证标准**　固定输入、精度和计时边界。核对上述信号和资源代价，"
                         "以两组输入的四次配对节时均超过噪声为准。单次 PC 采样不足以预测整核节时。", "",
                         f"**实验回看**　{link(m)} 相对 {n}，{delta(n, m)}。随机节时 {gains(edges[m])}，{decision(rows[m])}。", ""]
        elif n in ("l29_copy_order", "l_ref"):
            page += ["", "## 终点核对", "", "对照 [原始特化](l_ref.md) 与 [逐步还原版](l29_copy_order.md)。"
                     "两者的差距包含代码组织和指令调度，不归给最后一次拷贝顺序变更。"]
        else:
            page += ["", f"本支到此结束。下一项独立实验需回到[路线表]({track}.md)所列的直接父版。"]
        if n in edges:
            page += ["", "## 父子配对", "", "表中每格为一轮 7 个批均值的中位数。补测时父子同时重跑，父版数值可与全表首次计时略有不同。", "",
                     "| 输入 | 正序父 → 子 ms | 逆序父 → 子 ms | 正序 / 逆序节时 | A/A 噪声 |", "|---|---:|---:|---:|---:|"]
            for case, rec in edges[n].items():
                times = [" → ".join(f"{median(r[s + '_us']) / 1000:.5f}" for s in ("parent", "child")) for r in rec["rounds"]]
                saving = " / ".join(f"{v:+.3%}" for v in compare(rec))
                page.append(f"| {case} | {times[0]} | {times[1]} | {saving} | {rec['noise']:.3%} |")
            batch = load(d / f"{n}.json")["batch"]
            page += ["", "<details>", f"<summary>配对原始计时 · {batch} 批次 · 微秒</summary>", "",
                     "每行依次列出 7 个批均值。最后一列为 A/A 正序、逆序的中位数。", "",
                     "| 输入 | 版本 | 正序 | 逆序 | A/A |", "|---|---|---|---|---|"]
            for case, rec in edges[n].items():
                for side, name in [("parent", p), ("child", n)]:
                    samples = [r[side + "_us"] for r in rec["rounds"]] + [rec["aa"][name]]
                    cells = [", ".join(f"{v:.3f}" for v in vs) for vs in samples]
                    page.append(f"| {case} | {name} | " + " | ".join(cells) + " |")
            page += ["", "</details>"]
        # Keep the mainline comparison readable even when many controls share a parent.
        if performance and spec["group"] == "mainline":
            children = [m for m in children if plan[m]["group"] == "mainline"]
        group = list(dict.fromkeys(([p] if p != "-" else []) + [n] + children + [endpoint]))
        if n == "l_ref":
            group.append("l29_copy_order")
        page += ["", "## 相邻实测", "", "H20-3e，M×N×K 为 4096×8192×8192。FP16 输入、累加和输出。只计 GEMM，"
                 "预排 B 与参考计算在计时外。下表为两轮 14 个样本的中位数及范围。全量对照 cuBLAS FP32 累加，整数输入误差均为零。", "",
                 "| 版本 | 整数 ms | 均匀随机 ms | 随机 TFLOP/s | 最大相对 L2 |", "|---|---:|---:|---:|---:|"]
        for m in group:
            def fmt(case):
                a = rows[m][case]
                return f"{a['ms']:.4f} [{a['low']:.4f}, {a['high']:.4f}]"
            v = rows[m]["uniform"]
            page.append(f"| {link(m)} | {fmt('integer')} | {fmt('uniform')} | {FLOPS/v['ms']:.2f} | {v['rel']:.6f} |")
        pc = (d / "kda" / f"stall_hotspots_{n}.txt").read_text()
        samples, file, lineno, stall, count = re.search(r"^\s*0\s+(\d+)\s+(\S+)\s+(\d+)\s+(\w+): (\d+)", pc, re.M).groups()
        total = int(raw["smsp__pcsamp_sample_count"])
        page += ["", "## NCU 分解", "", f"最热源行 `{file}:{lineno}` 占 {samples}/{total} 个 PC 样本，"
                 f"其中 `{stall}` 有 {count} 个。采样位置包含编译器行号映射和等待，不能直接解释为该行可节省的时间。", "",
                 f"目标函数静态 SASS 摘要为 {asm[n][0]}。下表来自动态计数器。", "",
                 "| [指标定义](metrics.md) | " + " | ".join(group) + " |", "|---|" + "---:|" * len(group)]
        for k, (label, _, _) in FIELDS.items():
            if track.startswith("leet") and k in ("tmal", "tmas", "red", "atom", "wg"):
                continue
            cells = [value(metrics[m], k) for m in group]
            cells[group.index(n)] = "**" + cells[group.index(n)] + "**"
            page.append(f"| {label} | " + " | ".join(cells) + " |")
        cov = coverage[n]
        page += ["", "## 复现与覆盖", "",
                 f"运行 `bash gemm/fp16/tools/run.sh {track} {path_for(track, n)}`。"
                 f"目标 grid 共 {int(raw['launch__grid_size'])} CTA，每 CTA {int(raw['launch__block_size'])} 线程。"
                 f"KDA {cov['valid']}/{cov['total']}，原始指标 {cov['raw_count']}。"
                 f"本地采集在 `{d}/{n}.ncu-rep`，同名目录保存四轮日志和 SASS。", "",
                 f"源码 SHA-256 为 `{row['sha256']}`。"]
        if row.get("measured", row["sha256"]) != row["sha256"]:
            page += ["", "历史采样后仅更新文件头编译命令中的目录。已按原路径还原注释并核验采样时 SHA-256 "
                     f"`{row['measured']}`。"]
        assert row["sha256"] == hashlib.sha256(path_for(track, n).read_bytes()).hexdigest()
        (REPORT / f"{n}.md").write_text("\n".join(page) + "\n")
    (REPORT / f"{track}.md").write_text("\n".join(index) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("codex-output/fp16"))
    parser.add_argument("--track", choices=tuple(PLAN))
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    for track in ([args.track] if args.track else PLAN):
        build(track, args.out)
    lines = ["# 指标与分母", "", "[测试方法](../README.md) · [LeetCUDA](leet.md) · [Humming](humming.md)", "",
             "M 为百万，GB 为十进制十亿字节。分子分母来自同一目标 launch。SM 极差为 100 × (1 − min/max)，"
             "PC 为 100 × 原因样本数 / 全部样本数。其余多项相加后除以换算系数。"
             "普通读写、异步拷贝、LDSM、TMA 分属不同计数器，普通读写为零不能推出没有访存。", "",
             "| 显示名 | NCU 原名 | 换算系数 |", "|---|---|---:|"]
    for label, keys, scale in FIELDS.values():
        lines.append(f"| {label} | " + "、".join(f"`{n}`" for n in keys.split()) + f" | {scale:g} |")
    (REPORT / "metrics.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
