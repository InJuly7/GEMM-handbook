"""Compare KDA stage attribution with independent selection counters."""
import csv
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(name):
    with (ev/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
stages={(r['mode'],r['version']):r for r in read('paths')}
events={(r['mode'],r['version']):r for r in read('counters') if r['batch'] in ('p9','longmetrics') and r['stage']=='ragged'}
print('# 按两个 64 位字判断连续四项是否相同\n')
print('主循环按位比较，命中时直接累加四项。若有一项不符，或含行首填充，就逐项检查。尾部保留标量处理。所有位模式按原规则处理，未从取样推断整行。见[设备端差异](patches/ay3-bd2.diff)。\n')
print('KDA 每个版本各 24 对连续调度，显示分段中位数。HIP 计数器另采，表中只看选择核。外存读量按 TCC 请求大小估算。完整计时见[正逆序](round50.md)和[位置轮换](rotation.md)。\n')
print('| 输入 | 版本 | 选择 μs | 修复 μs | 选择 VALU 指令 | VMEM 读指令 | 估算读 MiB |')
print('|---|---|---:|---:|---:|---:|---:|')
for m in 'LCJ':
    for n in ('ay3','bd1','bd2'):
        s=stages[m,n]
        e=events[m,n]
        assert s['pairs']=='24' and e['SQ_INSTS_VMEM_RD']==events[m,'ay3']['SQ_INSTS_VMEM_RD']
        print(f"| {m} | {n} | {float(s['select_us']):.2f} | {float(s['repair_us']):.2f} | {int(e['SQ_INSTS_VALU']):,} | {int(e['SQ_INSTS_VMEM_RD']):,} | {int(e['read_bytes_model'])/2**20:.2f} |")
print("""
L 有约 800K 项，8192 项前缀外绝大多数向量完全相同。bd2 的选择 VALU 指令少约 21.8%，选择节省 18.88 μs。C 的选择 VALU 指令也减少，但完整时间在位置轮换时未稳定过线，不能按指令数等比例推算性能。

J 每 16 项出现近邻值，许多 wave 需要执行两条分支。bd2 的选择 VALU 指令反增约 12.0%，选择多用 26.72 μs。稀疏变化密度与成本的关系仍需单独扫描。J 的主要时间依然花在修复，单独消除这次回退无法解决修复瓶颈。
""")
print('## 按行长或周围样本切换循环\n')
print('| 输入 | 版本 | 选择 μs | 修复 μs | 选择 VALU 指令 | VMEM 读指令 | 估算读 MiB |')
print('|---|---|---:|---:|---:|---:|---:|')
for e in read('counters'):
    if e['batch']!='gatemetrics' or e['stage']!='ragged': continue
    m,n=e['mode'],e['version']
    s=stages[m,n]
    print(f"| {m} | {n} | {float(s['select_us']):.2f} | {float(s['repair_us']):.2f} | {int(e['SQ_INSTS_VALU']):,} | {int(e['SQ_INSTS_VMEM_RD']):,} | {int(e['read_bytes_model'])/2**20:.2f} |")
print("""
be0 在长度至少 262144 项时整向量判断，be2 用连续 64 项决定是否使用此循环。在 J 上即使 be0 的长度条件没有触发，VALU 指令也增加了约 5.6%。be2 的向量读指令更增加了 396,708 条，远多于 856 行各 16 个 wave 一次探测的 13,696 条。估算的外存读字节数基本不变，不能把更多读指令解释成同等比例的外存流量增长。
""")
