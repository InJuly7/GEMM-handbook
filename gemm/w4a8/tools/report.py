"""Render one reproducible W4A8 report per standalone program after verification."""
import argparse
from pathlib import Path
from statistics import median

from check import BASE, CASES, CONTROLS, MAIN, NAMES, TAGS, verify

REPORT = BASE / "reports"
FIELDS = [
    ("Tensor 活跃 %", "sm__pipe_tensor_type_hmma_hgmma_qgmma_imma_igmma_bmma_bgmma_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("ALU 活跃 %", "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("动态 warp 指令 M", "smsp__inst_executed.sum", 1e6),
    ("寄存器/线程", "launch__registers_per_thread", 1),
    ("活跃 warp %", "sm__warps_active.avg.pct_of_peak_sustained_active", 1),
    ("TMA 读", "smsp__sass_inst_executed_op_tma_ld.sum", 1),
    ("TMA 写", "smsp__sass_inst_executed_op_tma_st.sum", 1),
    ("DRAM 读 MiB", "dram__bytes_read.sum", 2**20),
    ("DRAM 写 MiB", "dram__bytes_write.sum", 2**20),
    ("L2 命中 %", "lts__t_sector_hit_rate.pct", 1),
    ("共享读冲突", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 1),
    ("PC 样本", "smsp__pcsamp_sample_count", 1),
    ("数学管线阻塞 PC %", "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle", None),
    ("短依赖 PC %", "smsp__pcsamp_warps_issue_stalled_short_scoreboard", None),
    ("长依赖 PC %", "smsp__pcsamp_warps_issue_stalled_long_scoreboard", None),
]
SOURCE = "https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/datatype/dequant_fused.cuh"
NOTES = {
    "scalar": "逐元素解码并乘尺度，再转 E4M3。检查 F2FP 数量，下一步直接构造字节，避免浮点往返。",
    "bits": "对零和最小非零值单独处理，其余幅值直接拼接指数和尾数。检查 ALU 活跃与指令量，下一步把每个指数对应的八个结果提前算好。",
    "table": "每个尺度只算两张四字节表，仍逐个移位、选择和拼接。检查动态指令量，下一步一次选择四字节。编译器也可能为标量表达式生成 PRMT。",
    "prmt": "保留相同两张表，用 __byte_perm 同时选择四个字节。检查动态指令与 Tensor 活跃，再分别测试指数提取、符号合并和选择指令。",
    "dp4a": "只用无符号四路点积代替移位取尺度，观察 IDP.4A 和 ALU 管线。用整核时间判断是否值得保留。",
    "lop3": "只把掩码和按位或换成上游 lop3_and_or。检查编译器是否已合并表达式。",
    "ptx": "仅将 __byte_perm 换成上游 prmt.b32，保持选择掩码。观察 LOP3 数量和整核时间。",
    "original": "使用上游原始融合函数，作为逐位校验和同批性能参照。它同时包含多处实现差异，不作单点归因。",
}
LINES = dict(scalar=57, bits=16, table=17, prmt=22, dp4a=62, lop3=26, ptx=22, original=57)


def pct(gain):
    return f"{float(gain):+.4%}"


def link(n):
    return f"[{n}]({n}.md)" if n != "-" else "—"


def status(r):
    if "gain" not in r:
        return "独立参照" if r["strategy"] == "reference" else "起点"
    return "稳定加速" if r["stable"] else "未稳定加速"


def throughput(r):
    return 2 * 4096 * 8192**2 / r["mixed"] / 1e6


def value(r, name, scale):
    m = r["metrics"]
    return m[name] / (scale or (m["smsp__pcsamp_sample_count"] / 100))


def render(out):
    rows = verify(out)
    REPORT.mkdir(exist_ok=True)
    index = ["# Humming W4A8 · 融合反量化专项", "", "[整核还原路线](route.md) · [源码与方法](../README.md) · [指标定义](#指标定义)", "",
             "H20-3e，4096 × 8192 × 8192，MXFP4 × E4M3 → FP16。实测对象为完整 GEMM。正数表示节时，独立耗时为两轮 14 个批均值的中位数。",
             "", "按 mixed 正序和逆序各自的父子中位数计算节时，均值须严格超过 +0.5% 才能直接入选。稳定性另看两种输入的四次配对与 A/A 噪声。"]
    for group, names in [("解码专项", MAIN), ("独立对照", CONTROLS), ("上游参照", ["original"])]:
        index += ["", f"## {group}", "", "| 版本 | 父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正序 / 逆序 | 平均节时 | 判定 |",
                  "|---|---|---|---:|---:|---:|---|---:|---|"]
        for n in names:
            r = rows[n]
            gains = " / ".join(map(pct, r["cases"]["mixed"]["gain"])) if "gain" in r else "—"
            avg = pct(r["gain"]) if "gain" in r else "—"
            index.append(f"| {link(n)} | {link(r['parent'])} | {r['title']} | {r['unit']:.2f} | {r['mixed']:.2f} | "
                         f"{throughput(r):.2f} | {gains} | {avg} | {status(r)} |")
    index += ["", "## 指标定义", "", "动态计数来自独立 mixed 采样。PC 占比的分母是该版本的 PC 总样本数，不能换算为可节省时间。", ""]
    index += [f"- {label}　`{key}`" for label, key, _ in FIELDS]
    for n in NAMES:
        r = rows[n]
        p = r["parent"]
        children = [x for x in rows if rows[x]["parent"] == n]
        group = list(dict.fromkeys(([p] if p != "-" else []) + [n] + children + ["prmt", "original"]))
        role = "解码专项" if n in MAIN else "独立对照" if n in CONTROLS else "上游参照"
        anchor = "#L23" if n != "original" else ""
        page = [f"# {n} · {r['title']}", "", f"[路线总表](index.md) · [独立 CUDA 源码](../{r['src'].relative_to(BASE)}{anchor}) · "
                f"[上游位置]({SOURCE}#L{LINES[n]}) · [负载与复现](../README.md)", "",
                f"**{role} · {status(r)}**　mixed {r['mixed']:.2f} μs，{throughput(r):.2f} TFLOP/s。", "",
                f"{NOTES[n]} 策略 `{r['strategy']}`。"]
        if p != "-":
            page += ["", f"相对 {link(p)} 的 mixed 平均节时为 **{pct(r['gain'])}**。"
                     + ("超过 +0.5% 且通过噪声检查。" if n in MAIN else "未达到解码专项的保留条件。"),
                     "", "| 输入 | 正序父 → 子 μs | 逆序父 → 子 μs | 正序 / 逆序节时 | A/A 噪声 |", "|---|---:|---:|---|---:|"]
            for case, c in r["cases"].items():
                pair = [f"{median(s['parent_us']):.3f} → {median(s['child_us']):.3f}" for s in c["rounds"]]
                page.append(f"| {case} | {' | '.join(pair)} | {' / '.join(map(pct,c['gain']))} | {c['noise']:.4%} |")
            if rows[p]["code"] == r["code"]:
                page += ["", "目标函数的 SASS 编码与直接父版相同。"]
        page += ["", "## 实测与后继验证", "", f"Tensor 活跃 {value(r,*FIELDS[0][1:]):.2f}%，动态 warp 指令 "
                 f"{value(r,*FIELDS[2][1:]):.2f} M。以下比较均固定同一调度，独立计时决定取舍。"]
        for child in children:
            v = rows[child]
            page += ["", f"- {link(child)}　{v['title']}。Tensor 活跃 {value(v,*FIELDS[0][1:]):.2f}%，动态指令 "
                     f"{value(v,*FIELDS[2][1:]):.2f} M，mixed 节时 {pct(v['gain'])}，{status(v)}。"]
        page += ["", "## NCU 与 SASS", "", "| [指标定义](index.md#指标定义) | " + " | ".join(map(link, group)) + " |",
                 "|---|" + "---:|" * len(group)]
        for label, key, scale in FIELDS:
            page.append(f"| {label} | " + " | ".join(f"{value(rows[v],key,scale):.3f}" for v in group) + " |")
        for op in r["ops"]:
            page.append(f"| 静态 {op} | " + " | ".join(str(rows[v]["ops"][op]) for v in group) + " |")
        kind, count, share, location, instruction = r["wait"]
        page += ["", f"KDA 等待样本最多的位置为 `{location}` 的 `{instruction}`，{kind} 共 {count} 个，占热点分析样本的 {share}。"
                 "位置由编译器行号映射得到，不能据此把整段等待归因给解码。"]
        cov = r["coverage"]
        page += ["", f"每版计时前后校验全部 33,554,432 项，与上游逐位相同。unit 误差为零。mixed 对 FP32 参考最大绝对误差 "
                 f"{r['error']['mixed'][0]:.6f}，相对 L2 {r['error']['mixed'][1]:.8f}。", "",
                 "<details><summary>原始批均值 · μs</summary>", "", "| 输入 | 顺序 | 七个批均值 |", "|---|---|---|"]
        for case in CASES:
            for tag in TAGS:
                page.append(f"| {case} | {tag} | " + ", ".join(f"{x:.6f}" for x in r["samples"][case][tag]) + " |")
        page += ["", "</details>", "", f"KDA {cov['valid']}/{cov['total']}，原始指标 {cov['raw_count']}。本地采集 `$OUT/{n}.ncu-rep`，"
                 f"热点 `$OUT/kda/stall_hotspots_{n}.txt`。源码 SHA-256 为 `{r['sha']}`。"]
        (REPORT / f"{n}.md").write_text("\n".join(page) + "\n")
    (REPORT / "index.md").write_text("\n".join(index) + "\n")
    print("\n".join(index[:28]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("codex-output/w4a8"))
    render(parser.parse_args().out)
