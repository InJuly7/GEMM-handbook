"""Compare sparse rank and list experiments using only the special balanced driver."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
with (ev/'paths.csv').open() as f:
    paths={(r['mode'],r['version']):r for r in csv.DictReader(f) if r['mode'] in ('J256','J1024')}
assert all(k in paths for k in [('J256','bg1'),('J256','bi2'),('J1024','bg1'),('J1024','bi2')])
print('# 高度稀疏的同桶近邻值\n')
print('固定 144 行，宽度 524288，行长减去行号。主体为 −1，每隔若干项放一个与 −1 邻近的分数，末项为正无穷。KDA 使用[与扫描相同的主程序](tools/sweep.py)，每次只加载一个库，保留 24 对连续设备调度。\n')
print('| 变化间距 | 版本 | 选择 μs | 修复 μs | 路径 μs | 修复占比 |')
print('|---:|---|---:|---:|---:|---:|')
for (m,n),p in sorted(paths.items(),key=lambda kv:(int(kv[0][0][1:]),kv[0][1])):
    assert p['pairs']=='24'
    print(f"| {m[1:]} | [{n}](src/{n}.cu) | {float(p['select_us']):.2f} | {float(p['repair_us']):.2f} | {float(p['span_us']):.2f} | {p['repair_pct']}% |")
print("""
变化间距为 1024 时，每行最多约 512 个扰动点，另有末尾正无穷。只要被采样的值确实为 −1，且先前的分支条件成立，就可能用计数证明它是第 2048 个分数。间距为 256 时，扰动点已接近 K，不能直接假设第 K 项仍是 −1。设备上的严格胜出计数和同分数量共同决定是否跳过桶内选择。

[完整双序计时](anchorwide.md) · [精确阈值专项](evidence/verify/anchor-r55.jsonl) · [KDA 分段原始表](evidence/paths.csv)
""")
if ('J1024','bq4') in paths:
    old,new=(paths['J1024',n] for n in ('bq1','bq4'))
    print('## 一行回退的影响\n')
    print(f"在[未平移的逐行检查](routes.md)中，bq1 的第 0 行没有进入列表，其余 143 行都进入列表。bq4 复用同一粗桶中相邻且位模式相同的样本，144 行都走列表。选择用时从 {float(old['select_us']):.2f} 变为 {float(new['select_us']):.2f} μs，修复从 {float(old['repair_us']):.2f} 降至 {float(new['repair_us']):.2f} μs。KDA 量到的是整批调度，单行原因来自独立的分支记录。\n")
    print('把扰动整体平移一项时，bq4 的第 0 行仍回退。不能将单个相位的四倍加速外推到任意稀疏行。[14 组长度和间距](gatedwide.md) · [常规输入](round63.md) · [采样改动](patches/bq1-bq4.diff)\n')
