"""Independently check the DPP scan, the changed sampling positions and the archived run."""

from pathlib import Path
from hashlib import sha256
import re
import gzip
import numpy as np
from route import data
from followup import table, counters
from combination import vote_check


def scan32(x):
    row = x.reshape(-1, 16).copy()
    for k in (1, 2, 4, 8):
        row[:, k:] = row[:, k:] + row[:, :-k]
    row[1::2] += row[::2, 15:16]
    return row.reshape(-1, 32)


def scan_audit():
    rng = np.random.default_rng(20261230)
    # Includes histogram counts and pairs of 16-bit counters without inter-field carries.
    x = rng.integers(0, 17, (1024, 1024), dtype=np.uint32)
    x[0, :] = 0
    x[1, :] = 12
    x[2, :] = 0
    x[2, ::32] = 384
    x[3, :] = 0
    x[3, 31::32] = 384
    x[512:] += rng.integers(0, 17, x[512:].shape, dtype=np.uint32) << 16
    inc = scan32(x).reshape(-1, 32, 32)
    prefix = scan32(inc[:, :, 31])
    before = inc.reshape(x.shape) - x
    before.reshape(-1, 32, 32)[:, 1:] += prefix[:, :-1, None]
    for shift in (0, 16):
        raw = (x >> shift) & 65535
        exact = np.cumsum(raw, axis=1, dtype=np.uint64)
        assert np.array_equal((before >> shift) & 65535, exact - raw)
        assert np.array_equal((prefix[:, -1] >> shift) & 65535, exact[:, -1])
    root = Path("evidence/rank")
    assert (root / "exit.log").read_text() == "OK\n"
    assert re.search(
        r"^6\s+\S+\s+\S+\s+auto\s+\S+\s+0%\s+0.0%",
        (root / "status.log").read_text(),
        re.M,
    )
    files = (root / "files.sha").read_text().splitlines()
    assert len(files) == 4
    for entry in files:
        key, path = entry.split()
        p = Path(path)
        assert (
            sha256((p if p.exists() else Path("..") / p).read_bytes()).hexdigest()
            == key
        )
    logs = (root / "run.log").read_text().splitlines()
    assert (
        len(logs) == 12
        and "pci_bus_id=192," in logs[0]
        and logs[1] == "rows 256 indices 1048576"
    )
    for j in range(2):
        meta = np.loadtxt(root / f"meta-{j}.csv", dtype=np.int32, delimiter=",")
        assert meta.shape == (256, 4)
        marker, hint, split, skip = meta.T
        assert (marker == -2).all() and (hint & 4095 == 2047).all()
        start = np.arange(256) % 8 if j == 0 else np.zeros(256, dtype=int)
        assert (
            (split >= 8192).all()
            and ((split + start) % 4 == 0).all()
            and (skip % 4 == 0).all()
            and (skip > 0).all()
        )
        assert np.array_equal(hint >> 12, np.repeat([0x43F, 0xBC0], 128))
        assert np.array_equal(split, 8192 + (-start) % 4)
        assert (skip == 24572).all()
        length = 32768 - skip
        assert (length + start % 4 <= 12288).all() and (split < length).all()
        for i, n in enumerate(["ay3", "bh0", "bj2", "bn1", "e01"]):
            key = (
                Path(f"evidence/fusion/{n}.sha").read_text().splitlines()[1].split()[0]
            )
            assert (
                logs[2 + i * 2 + j] == f"{n} {key} {j} ok {length.min()} {length.max()}"
            )
    print("DPP scan reference", x.size, "prefixes, rank inputs", len(logs) - 2, "sets")


def stages():
    clocks = {(r["mode"], r["version"]): r for r in data("fusion_critical")}
    rows = ["| 输入 | ay3 | bh0 | bj2 | bn1 | e01 |", "|---|---:|---:|---:|---:|---:|"]
    for m in "CHAORTLJ":
        pairs = [
            f"{float(clocks[m, n]['select_us']):.2f} / {float(clocks[m, n]['repair_us']):.2f}"
            for n in "ay3 bh0 bj2 bn1 e01".split()
        ]
        rows.append(
            f"| [{m}](../evidence/fusion_trace/{m}.csv.gz) | "
            + " | ".join(pairs)
            + " |"
        )
    return "\n".join(rows)


def signatures():
    rows = [
        "| 版本 | 选择哈希前缀 | 修复哈希前缀 | DPP 加法 | ds_bpermute | 修复 VGPR |",
        "|---|---|---|---:|---:|---:|",
    ]
    isa = {(r["version"], r["stage"]): r for r in data("isa")}
    for n in "ay3 bh0 bj2 bn1 e01".split():
        f = Path(f"evidence/fusion/{n}.s.gz")
        body = re.search(
            r"Begin function \S*topk_repair_kernel.*?\n(.*?)End function",
            gzip.open(f, "rt").read(),
            re.S,
        )[1]
        repair = isa[n, "repair"]
        assert sha256(body.encode()).hexdigest() == repair["signature"]
        dpp = re.findall(r"v_add_u32_dpp .*?row_shr:(\d+)", body)
        assert dpp == (["1", "2", "4", "8"] * 4 if n in ("bj2", "bn1", "e01") else [])
        rows.append(
            f"| [{n}](../{f}) | {isa[n, 'ragged']['signature'][:10]} | {repair['signature'][:10]} | {len(dpp)} | {body.count('ds_bpermute')} | {repair['vgpr']} |"
        )
    return "\n".join(rows)


def main():
    scan_audit()
    lines = [
        "# bn1 的选择、修复和短行采样",
        "[入口](../README.md) · [八组原始计时](fusion.md) · [分段时间戳](../evidence/fusion_critical.csv) · [逐项配对](../evidence/compare.csv)",
        "卡 6 上用原 ak2 驱动按 ak2、ay3、bh0、bj2、bn1、e01 加载，再换成逆序。每个顺序 13 轮，按各自中位数算比例，再平均。平均节时超过 0.5% 且两个顺序各自超过最大 A/A 才计提速。完整计时来自无 profiler 的 HIP event。",
        "**bn1 相对 ay3 八组都提速，相对 bh0 六组提速、L 和 J 持平。** C 为 458.40 → 433.76 → 429.17 μs。独立压力测试中，16K 行的中心样本从 16 票降至 15 票可让 bn1 从 165.60 慢到 384.61 μs。下方单独报告这个反例。",
        "## 相对两个基线",
        table("fusion", "CHAORTLJ", [("ay3", "bn1"), ("bh0", "bn1")]),
        "## 两步变化",
        "[bh0 → bj2](../patches/bh0-bj2.diff) 仅将缓存修复的两个前缀计算改为 DPP。每 16 项扫描后合并为 32 项，再对 32 个组的总数扫描。[bj2 → bn1](../patches/bj2-bn1.diff) 移植 d04 的短行位图合并、中心桶复用与广播。这一步含多项改动，单点实验见[拆分对照](combination.md)。",
        signatures(),
        table("fusion", "CHAORTLJ", [("bh0", "bj2"), ("bj2", "bn1")]),
        "相对 bj2，bn1 在 A、O、R、T 都超过门槛，C、H 却分别慢 0.56% 和 0.76%。这些长行没有进入短行分支，两序计时的差距不能直接归因于采样。修复的收益应看 bh0 → bj2，不能把 bn1 对 ay3 的全部收益都算成 DPP 的效果。",
        "设备时间戳中的 C 修复从 bh0 的 129.36 到 bj2 的 123.92 μs，bn1 为 124.64 μs。C 的选择为 293.68、292.72、292.56 μs。下降主要来自修复。",
        "### 设备时间戳",
        "每格为选择 / 修复的中位数，单位 μs。每组来自独立 rocprof 进程的 24 对调用。独立中位数不能直接相加。",
        stages(),
        "### 缓存修复",
        "C 有 850 行进入溢出队列。每个使用两次扫描的块有 16 个 wave，静态少 16 条 ds_bpermute，预期共减少 850 × 16 × 16 = 217600 条 LDS 指令。下表按整个修复内核统计。",
        counters("fusion", "CHLJ", "bh0 bj2 bn1", "repair"),
        "实测 C、H 的修复 LDS 指令都从 600202 减到 382602，L 少 36864 条，即 144 × 16 × 16。J 没有减少。四组修复 VMEM 读指令都不变。",
        "### 短行选择",
        counters("fusion", "AORT", "bj2 bn1 e01", "ragged"),
        "## 中心采样的反例",
        "在 [e01](../patches/bn1-e01.diff) 上仅把 64 个连续样本换成均布位置，中心桶和 16 票门槛保持不变。每行 2048 个 1，其余为 0，中心为 0。表中首、中、均匀为三个采样方案对 0 的票数。每组 856 行，均不溢出。独立 [Python 驱动](../evidence/fusion_votes/driver.py) 使用原库，检查 NumPy 排序、队列和输入后，跑两序各 13 轮。与原驱动分列。",
        vote_check(fusion=True),
        "首 64 点全部为 0、中心只剩 15 票时，bn1 → e01 在 8K 从 230.00 降至 134.91 μs，在 16K 从 384.61 降至 170.21 μs。中心原本达到门槛的六组中，e01 反而慢约 0.9%–2.2%。均匀点仍会受周期输入影响。两种采样只影响聚合开关，以上为性能风险。",
        table("fusion", "CHAORTLJ", [("bn1", "e01"), ("bh0", "e01")]),
        "在原驱动上，e01 相对 bh0 七组提速、J 持平。相对 bn1，H、O 提速，R 慢 0.73%。没有将 e01 作为所有短行的默认策略。",
        "## 正确性和边界",
        "[秩边界](../tools/rank_inputs.py) 在两类平台上分别令第 K 名距离桶上界为 31 / 32、63 / 64 等相邻键。256 行、两种起点传参，每库核对 1048576 个索引。读取第一阶段实际写出的[切点与提示](../evidence/rank/meta-0.csv)，检查各库一致，再单独启动修复核对结果。[独立记录](../evidence/rank/run.log)保留库哈希。另用 CPU 对照 1048576 个普通与打包前缀位置。该模型没有模拟设备调度。",
        "[单文件自测](../evidence/fusion_checks/standalone.log) · [压缩边界](../evidence/fusion_checks/frontier.log) · [复用](../evidence/fusion_checks/reuse.log) · [窗口](../evidence/fusion_checks/window.log) · [压力测试原始计时](../evidence/fusion_votes/measure.log)",
    ]
    Path("reports/fusion_analysis.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
