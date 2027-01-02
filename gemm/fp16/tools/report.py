"""Build linked reports from accepted logs, raw NCU counters and KDA PC samples."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from os.path import relpath
from pathlib import Path
import re
from statistics import mean, median

from mainline_lessons import LESSONS
from lineage import BASE, BATCHES, LIMIT, CAPTURE, EXTRA, HISTORY, MAINLINE, PLAN, experiment_dir, path_for, savings, verified_digest

METRICS = BASE / "mainline/report/metrics.md"
FLOPS = 2 * 4096 * 8192 * 8192 / 1e9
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
    body, = [s for s in text.split("Function : ") if re.match(r"_Z(?:4gemm|63hgemm|\d+gemm_fp16_)", s)]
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
        marker = {"lane-n": "const int n = wn + 8 * j", "slots3": "constexpr int STAGES = 3;",
                  "mma": "HMMA16816(acc", "ld-a": "LDMATRIX_X4(ra", "ld-b": "LDMATRIX_X2_T(rb",
                  "pad-b": "LDB = 136", "xor-a": "physical = ak ^", "async-a": "to_shared(ad)), as, 16);",
                  "async-b": "to_shared(bd)), bs, 16);", "lookahead": "for (int i = STAGES - 1; i < tiles;",
                  "next-a": "read_a(0, 0);", "next-b": "read_b(0, 0);", "wait1": "CP_ASYNC_WAIT_GROUP(1);"}
        if any("st_gmem_C_r" in line for line in s):
            marker.update({"xor-a": "^ ((st_smem_A_r", "async-a": "to_shared(st_smem_A)), ld_gmem_A",
                           "async-b": "to_shared(st_smem_B)), ld_gmem_B"})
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
            for i in range(a, max(b, a + 1)):
                if i < len(s) and s[i].strip() and not s[i].strip().startswith(("//", "#include")):
                    return i + 1
    raise ValueError(name)


def decision(row):
    if "passed" not in row:
        return "原版参照" if row["strategy"] == "reference" else "起点"
    return "稳定加速" if row["passed"] else "未稳定加速"


def compare(case):
    return [float(value) for value in savings(case)]


def gains(edge):
    return " / ".join(f"{v:+.2%}" for v in compare(edge["uniform"]))


ROUTE = METRICS.with_name("README.md")
INDEX = {t: BASE.joinpath("experiments/report", experiment_dir(t).name, "README.md")
         for t in PLAN}
PAGES = {n: INDEX[t].with_name(n + ".md") for t in PLAN for n in PLAN[t]}
for n, src in (HISTORY | EXTRA | MAINLINE).items():
    folder = ROUTE.parent if n in MAINLINE else BASE / "experiments/report/intermediate"
    PAGES[n] = folder / (src.stem + ".md")


def save(path, lines):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(lines) + "\n")


def save_index(track, header, rows):
    """A single-track rebuild must preserve the other batch in the same table."""
    path = INDEX[track]
    if path.exists():
        for line in path.read_text().splitlines():
            match = re.match(r"\| \[(\w+)\]\(", line)
            if match:
                rows.setdefault(match[1], line)
    order = [n for t in INDEX if INDEX[t] == path for n in PLAN[t] if n not in HISTORY]
    save(path, header + [rows[n] for n in order if n in rows])


def build(track, root):
    if track in ("humming", "experiments"):
        from standalone_report import build as build_standalone
        return build_standalone(track)
    d = root / track
    plan = PLAN[track]
    rows = load(d / "summary.json")
    coverage = load(d / "kda/coverage.json")
    if plan.keys() != rows.keys() or rows.keys() != coverage.keys():
        raise ValueError(f"incomplete archive: {track}")
    edges, metrics, asm, loc = {}, {}, {}, {}
    performance = track in BATCHES
    if performance:
        endpoint = [n for n in plan if plan[n]["group"] == "mainline"][-1]
    else:
        endpoint = "l_ref" if track == "leet_experiments" else "h12_stream"
    family = "LeetCUDA" if track.startswith("leet") else "Humming"
    category = "独立消融" if performance else "原版还原"
    for n, row in rows.items():
        if row["parent"] != "-":
            edges[n] = load(d / f"{n}.json")["cases"]
        metrics[n] = {x["name"]: x["value"] for x in load(d / "kda" / f"metrics_all_{n}.json")}
        asm[n] = sass(d / n / "sass.gz")
        loc[n] = line(track, n, row["parent"])

    def link(n, dest):
        return f"[{PAGES[n].stem}]({relpath(PAGES[n], dest)})" if n != "-" else "—"

    def source(n, dest):
        return f"{relpath(path_for(track, n), dest)}#L{loc[n]}"

    index_dir = INDEX[track].parent
    method = BASE / "README.md"

    def signal(n, k):
        return f"{FIELDS[k][0]} 为 {value(metrics[n], k)}"

    def delta(a, b):
        return "，".join(f"{FIELDS[k][0]} 从 {value(metrics[a], k)} 到 {value(metrics[b], k)}"
                        for k in plan[b]["signals"])

    index = [f"# FP16 · {category}实验", "", f"[结论和方法]({relpath(method, index_dir)}) · [指标口径]({relpath(METRICS, index_dir)})", "",
             "正数表示节时. LeetCUDA 沿用历史两组两序判定, Humming 用[独立版主测与保护规则](../standalone/README.md).", "",
             "| 版本 | 直接基线 | 实验内容 | 随机 ms | 正序 / 逆序节时 | 判定 |",
             "|---|---|---|---:|---:|---|"]
    if performance:
        index[-2] = index[-2].replace("判定 |", "平均节时 | 去向 | 判定 |")
        index[-1] += "---|---|"
    index[2:2] = [f"[返回 FP16 主线]({relpath(ROUTE, index_dir)})", ""]
    experiment_rows = {}
    for n, row in rows.items():
        if n in HISTORY:
            from mainline_report import render
            render(n, root)
            continue
        spec, raw = plan[n], metrics[n]
        p, title = row["parent"], row["title"]
        children = [m for m, info in plan.items() if info["parent"] == n]
        if n == "l13_async_b":
            children.reverse()
        random = row["uniform"]
        perf = gains(edges[n]) if n in edges else "—"
        table = ROUTE if n in MAINLINE else INDEX[track]
        folder = table.parent
        result = "切换实现" if n == "m00_base" else decision(row)
        entry = (f"| {link(n, folder)} | {link(p, folder)} | [{title}]({source(n, folder)}) | "
                 f"{random['ms']:.4f} | {perf} |")
        if performance:
            saving = f"{mean(compare(edges[n]['uniform'])):+.3%}" if n in edges else "—"
            selection = {"p09_ld_b": "异步搬运协同", "p13_slots": "双槽依赖", "p14_pingpong": "A 预取协同",
                         "m02_ring": "三级依赖", "m04_persistent": "WGMMA 协同", "m05_cta": "分块依赖"}.get(
                n, "主线" if spec["group"] == "mainline" else "对照")
            entry += f" {saving} | {selection} |"
        entry += f" {result} |"
        experiment_rows[n] = entry
        upstream = UPSTREAM["leet" if track.startswith("leet") else "humming"] + spec["source"].replace(":", "#L")
        dest = PAGES[n].parent
        heading = "FP16" if n in MAINLINE else category
        origin = "对应上游位置" if n in MAINLINE else f"思路来源 · {family}"
        page = [f"# {heading} · {PAGES[n].stem}", "", f"**{title}**", "",
                f"[路线表]({relpath(table, dest)}) · [本版代码]({source(n, dest)}) · [{origin}]({upstream}) · [测试口径]({relpath(method, dest)})", "",
                f"**{result}**　随机输入 {random['ms']:.4f} ms，{FLOPS / random['ms']:.2f} TFLOP/s。"]
        if performance:
            label = "性能主线" if spec["group"] == "mainline" else "消融实验"
            page += ["", f"**{label}**　[对应的旧版实验]({relpath(PAGES[spec['origin']], dest)}) 仅供核对策略。"]
            if n in edges:
                avg = mean(compare(edges[n]["uniform"]))
                status = "在 ±0.5% 内" if abs(mean(savings(edges[n]["uniform"]))) <= LIMIT else "在 ±0.5% 外"
                page.append(f"随机两轮平均节时 {avg:+.3%}，{status}。")
                if n in ("p09_ld_b", "p13_slots", "p14_pingpong"):
                    page.append("[流水依赖与反向消融](../README.md#流水与预取)")
                if n in ("m02_ring", "m04_persistent", "m05_cta"):
                    page.append("[保留的依赖与对照证据](../README.md#调度与分块)")
        if track == "leet" and "LDGSTS" in asm[n][0]:
            text = gzip.open(d / n / "sass.gz", "rt").read()
            opcodes = sorted(set(re.findall(r"\bLDGSTS[.A-Z0-9]+", text)))
            page += ["", "异步搬运指令为 " + "、".join(f"`{op}`" for op in opcodes) + "。"]
            if any("LTC128B" in op for op in opcodes):
                page.append("源码没有显式 L2 提示，编译产物带有 `LTC128B`。若父版没有该修饰，差异不能全部归于源码里的预取。")
        if n in edges:
            page.extend(["", f"与直接父版 {link(p, dest)} 配对的随机节时为 {perf}。{delta(p, n)}。"])
            if asm[p][1] == asm[n][1]:
                page.append("目标函数的 SASS 指令编码相同，源码差异未产生可区分的机器指令。网格大小由启动端指定，须另看 CTA 数。")
        page += ["", f"策略 `{row['strategy']}`，实验项 `{spec['point']}`。{spec['mechanism']}。"]
        if children:
            page += ["", "## 建议的优化方向", ""]
            for m in children:
                a, b = plan[m]["signals"]
                kind = "对照实验 · " if plan[m].get("group") == "controls" else ""
                reference = (f"同批参照 {link(endpoint, dest)} 分别为 {value(metrics[endpoint], a)} 和 "
                             f"{value(metrics[endpoint], b)}。" if n != endpoint else "以本版为基准做反向消融。")
                page += [f"### {kind}{rows[m]['title']}", "",
                         f"**本版指标**　{signal(n, a)}，{signal(n, b)}。{reference}", "",
                         f"**改哪里**　[只改这一项]({source(m, dest)})。{plan[m]['mechanism']}。", "",
                         "**验证标准**　固定输入、精度和计时边界。核对上述信号和资源代价，"
                         "以两组输入的四次配对节时均超过噪声为准。单次 PC 采样不足以预测整核节时。", "",
                         f"**实验回看**　{link(m, dest)} 相对 {PAGES[n].stem}，{delta(n, m)}。随机节时 {gains(edges[m])}，{decision(rows[m])}。", ""]
        elif n == "p15_next_a":
            page += ["", "下一版引入预排权重，后续继续优化流水和调度。"]
        elif n == "m08_stream":
            page += ["", "主线到此结束，反向验证见[实验目录](../../experiments/README.md)。"]
        elif n in ("l29_copy_order", "l_ref"):
            page += ["", "## 终点核对", "", "对照 [原始特化](l_ref.md) 与 [逐步还原版](l29_copy_order.md)。"
                     "两者的差距包含代码组织和指令调度，不归给最后一次拷贝顺序变更。"]
        else:
            page += ["", f"本支到此结束。下一项独立实验需回到[路线表]({relpath(table, dest)})所列的直接父版。"]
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
                    page.append(f"| {case} | {PAGES[name].stem} | " + " | ".join(cells) + " |")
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
            page.append(f"| {link(m, dest)} | {fmt('integer')} | {fmt('uniform')} | {FLOPS/v['ms']:.2f} | {v['rel']:.6f} |")
        pc = (d / "kda" / f"stall_hotspots_{n}.txt").read_text()
        samples, file, lineno, stall, count = re.search(r"^\s*0\s+(\d+)\s+(\S+)\s+(\d+)\s+(\w+): (\d+)", pc, re.M).groups()
        if n in MAINLINE and Path(file).name == n + ".cu":
            file = MAINLINE[n].name
        total = int(raw["smsp__pcsamp_sample_count"])
        page += ["", "## NCU 分解", "", f"采样时最热源行 `{file}:{lineno}` 占 {samples}/{total} 个 PC 样本，"
                 f"其中 `{stall}` 有 {count} 个。采样位置包含编译器行号映射和等待，不能直接解释为该行可节省的时间。", "",
                 f"目标函数静态 SASS 摘要为 {asm[n][0]}。下表来自动态计数器。", "",
                 f"| [指标定义]({relpath(METRICS, dest)}) | " + " | ".join(PAGES[m].stem for m in group) + " |", "|---|" + "---:|" * len(group)]
        for k, (label, _, _) in FIELDS.items():
            if track.startswith("leet") and k in ("tmal", "tmas", "red", "atom", "wg"):
                continue
            cells = [value(metrics[m], k) for m in group]
            cells[group.index(n)] = "**" + cells[group.index(n)] + "**"
            page.append(f"| {label} | " + " | ".join(cells) + " |")
        cov = coverage[n]
        measured = row.get("measured", row["sha256"])
        digest = verified_digest(path_for(track, n), track, measured)
        page += ["", "## 复现与覆盖", "",
                 f"运行 `OUT=codex-output/fp16-$(date +%s) bash gemm/fp16/tools/run.sh {'mainline' if n in MAINLINE else track} {path_for(track, n)}`。"
                 f"目标 grid 共 {int(raw['launch__grid_size'])} CTA，每 CTA {int(raw['launch__block_size'])} 线程。"
                 f"KDA {cov['valid']}/{cov['total']}，原始指标 {cov['raw_count']}。"
                 f"本地采集在 `{d}/{n}.ncu-rep`，同名目录保存四轮日志和 SASS。", "",
                 f"源码 SHA-256 为 `{digest}`。"]
        if measured != digest:
            page += ["", "文件头、启动说明和公共驱动已更新. [提取前后指纹](../../../tools/driver_manifest.json)核对通过, 采样 SHA-256 "
                     f"`{measured}`。"]
        save(PAGES[n], page)
    save_index(track, index, experiment_rows)


def archive_signature(root, track):
    """Bind the historical interpretation to its raw timings and KDA measurements."""
    digest = hashlib.sha256()
    for name in sorted(PLAN[track]):
        paths = [root / track / name / f"{tag}.log" for tag in ("fwd", "rev", "aa_fwd", "aa_rev")]
        paths.append(root / track / "kda" / f"metrics_all_{name}.json")
        if track == "leet" and (root / "extra/leet" / name).is_dir():
            paths.extend(root / "extra/leet" / name / path.name for path in paths[:4])
        for path in paths:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


ARCHIVE = Path("codex-output/fp16")
SIGNATURES = {
    "leet": "3deec9f174044e256ba3aa6d287a03f9a234fcf7610dbae40b5ba830ac0c3bde",
    "humming": "85bef5ba5ebb497de91158ab29a81101576df13d98542a30b9eb21e94a355b72",
}


def main():
    from lineage import ROUTE as STEPS
    from mainline_report import measurement_summary, render, write_indexes
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ARCHIVE)
    parser.add_argument("--track", choices=("mainline", *PLAN))
    parser.add_argument("--page", help="one mainline lesson by number or filename stem")
    parser.add_argument("--indexes", action="store_true", help="rebuild just the archived route and record index")
    args = parser.parse_args()
    tracks = [args.track] if args.track else [*BATCHES, "leet_experiments", "experiments"]
    n = None
    if args.page:
        n = next((k for k in (HISTORY | EXTRA | MAINLINE) if args.page == PAGES[k].stem or
                  (k in CAPTURE and args.page in (CAPTURE[k], CAPTURE[k][:2]))), None)
        if not n or args.track not in (None, "mainline"):
            parser.error("unknown mainline lesson or incompatible --track")
        if not args.track:
            tracks = [t for t in BATCHES if n in PLAN[t] or (n not in HISTORY and n in MAINLINE)]
    if args.indexes and (args.page or args.track or args.out.resolve() != ARCHIVE.resolve()):
        parser.error("--indexes uses the complete historical archive")
    if args.track == "mainline" or args.out.resolve() != ARCHIVE.resolve():
        measurement_summary(args.out, tracks, n)
        return
    for track in tracks:
        if track in SIGNATURES and archive_signature(ARCHIVE, track) != SIGNATURES[track]:
            parser.error("archive measurements changed. Use --out with a separate capture directory")
    from mainline_report import validate_route
    validate_route(ARCHIVE)
    if n:
        render(n, ARCHIVE)
        return
    if args.indexes:
        write_indexes(ARCHIVE)
        return
    for track in tracks:
        build(track, ARCHIVE)
    for key in MAINLINE:
        if key not in HISTORY and "leet" in tracks:
            render(key, ARCHIVE)
    if all(t in tracks for t in BATCHES):
        write_indexes(ARCHIVE)
    lines = ["# 指标与分母", "", "[测试方法](../../README.md) · [FP16 主线](README.md)", "",
             "M 为百万，GB 为十进制十亿字节。分子分母来自同一目标 launch。SM 极差为 100 × (1 − min/max)，"
             "PC 为 100 × 原因样本数 / 全部样本数。其余多项相加后除以换算系数。"
             "普通读写、异步拷贝、LDSM、TMA 分属不同计数器，普通读写为零不能推出没有访存。", "",
             "| 显示名 | NCU 原名 | 换算系数 |", "|---|---|---:|"]
    for label, keys, scale in FIELDS.values():
        lines.append(f"| {label} | " + "、".join(f"`{n}`" for n in keys.split()) + f" | {scale:g} |")
    save(METRICS, lines)


if __name__ == "__main__":
    main()
