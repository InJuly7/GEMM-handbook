"""Show event medians and independent KDA charges with a common input and controls."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
def rows(file):
    with (ev/(file+'.csv')).open() as f:
        return list(csv.DictReader(f))
data={(r['mode'],r['version']):r for r in rows('timing') if r['batch']=='prefetch'}
paths={(r['mode'],r['version']):r for r in rows('paths')}
print('# 从 ay3 到 bh0 的选择核\n')
print('三个版本共用同一修复源码。ay3 单向量预取后逐项处理。bg1 对短于 262144 项的流式行，以三向量为一组判断相同值。bh0 再提前发出下一组三个向量的加载。长行都使用双预取和一次四项的位比较。该切换只发生在单热点循环中。\n')
print('[同批完整计时](prefetch.md)用正逆序各 13 轮的 HIP event。KDA 用独立采集的每版 24 对调度，按阶段列出中位数。两种测量分别解读。\n')
print('| 输入 | 版本 | 完整 μs | 选择 μs | 修复 μs | 修复占比 |')
print('|---|---|---:|---:|---:|---:|')
for m in 'CLJ':
    for n in ('ay3','bg1','bh0'):
        t=data[m,n]
        p=paths[m,n]
        assert p['pairs']=='24'
        print(f"| {m} | [{n}](src/{n}.cu) | {float(t['median_us']):.2f} | {float(p['select_us']):.2f} | {float(p['repair_us']):.2f} | {p['repair_pct']}% |")
print("""
- C 的选择核节省约 30 μs。与同形状只读测量接近，不能把只读测试当作硬件峰值。后续优先查约 128 μs 的修复开销。
- L 的选择仍占 92% 以上。两版长行走相同算法，额外收益未超过噪声。
- J 的选择阶段也加快，但修复仍占约三分之二。适合另测精确名次与稀疏变化点计数。

## 如何解读预取

[第 53 轮](round53.md) 在固定的三向量分组上分离了预取改动。下表的计数器来自 C 的选择阶段。VM 等待随流水变化，不等同于整核时间。单独采集的等待量不可直接求和。
""")
print('| 版本 | VALU | VMEM 读 | VM 等待 | wave 周期 | 估算外存读 MiB |')
print('|---|---:|---:|---:|---:|---:|')
for r in rows('counters'):
    if r['batch']!='p11' or r['stage']!='ragged': continue
    print('| '+' | '.join([r['version']]+[f'{int(r[k]):,}' for k in ('SQ_INSTS_VALU','SQ_INSTS_VMEM_RD','SQ_WAIT_CNT_VM','SQ_WAVE_CYCLES')]+[f"{int(r['read_bytes_model'])/2**20:.2f}"])+' |')
print("""
bf2 → bg0 的读指令数相同，VM 等待计数下降，VALU 指令增加。单看选取 C 的最快版本会掩盖 L 上的负收益。需要结合[分布](mixed-prefetch.md)、[批量](gridscan.md)和[分组粒度](groups.md)判断。
""")
