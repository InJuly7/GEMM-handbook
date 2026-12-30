"""Attribute grouping effects separately for the initial scan and exact repair."""
import csv
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(name):
    with (ev/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
paths={(r['mode'],r['version']):r for r in read('paths')}
stats=[r for r in read('counters') if r['batch']=='p10' and r['stage']=='ragged']
assert [r['version'] for r in stats]==['ay3','bd2','bf0','bf1','bf2','bf3']
print('# 以多个 float4 为一组跳过相同项\n')
print('bf0、bf2、bf3 分别检查 2、3、4 个向量，bf1 为双向量预取版。相邻向量相隔一个线程块，每个 wave 的访问仍连续。只有整组按位相等且不含行首填充时才直接计数，余组和尾部逐项处理。见[相对 ay3 的改动](patches/ay3-bf2.diff)。\n')
print('## KDA 每阶段中位数，单位 μs\n')
print('| 输入 | 版本 | 选择 | 修复 | 调度跨度 | 修复占比 |')
print('|---|---|---:|---:|---:|---:|')
for m in 'CJL':
    for e in stats:
        n=e['version']
        if (m,n) not in paths: continue
        r=paths[m,n]
        assert r['pairs']=='24'
        print(f"| {m} | {n} | {float(r['select_us']):.2f} | {float(r['repair_us']):.2f} | {float(r['span_us']):.2f} | {r['repair_pct']}% |")
print('\n## C 选择核的独立计数器\n')
print('| 版本 | VALU | SALU | 分支 | VMEM 读 | 估算外存读 MiB | VM 等待 | wave 周期 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for e in stats:
    keys='SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_BRANCH SQ_INSTS_VMEM_RD'.split()
    tail=['SQ_WAIT_CNT_VM','SQ_WAVE_CYCLES']
    print('| '+' | '.join([e['version']]+[f'{int(e[k]):,}' for k in keys]+[f"{int(e['read_bytes_model'])/2**20:.2f}"]+[f'{int(e[k]):,}' for k in tail])+' |')
print("""
ay3 → bf2 的 C 选择 VALU 减少约 45%，分支减少约 67%，VMEM 读指令同为 465,274。VM 等待计数增长，wave 总周期仍下降。等待计数来自单独采集，不能和实测时间相加。C 的修复路径和选择阶段的输入读量没有相应下降，下一步优先检查加载重叠与同时驻留的块数。

[双序实测](round52.md) 中 C、H、J、X、Z 的收益在两序均超过同库 A/A 偏差。L 上 ay3 的整批正逆序中位数分别为 362.24、383.52 μs，存在漂移。bf2 对应为 382.56、408.80 μs，两序都慢，KDA 也指向选择核。L 的数据量与 C 接近，但只有 144 行，不能直接归因为行长。
""")
