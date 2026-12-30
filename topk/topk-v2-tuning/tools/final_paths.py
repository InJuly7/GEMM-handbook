"""Read verified KDA intervals and isolated HCU counters for the same binaries."""
from pathlib import Path
import csv

ev=Path(__file__).resolve().parents[1]/'evidence'
def rows(name):
    with (ev/name).open() as f:
        yield from csv.DictReader(f)

paths={(d['mode'],d['version']):d for d in rows('paths.csv')}
counts={(d['mode'],d['version'],d['stage']):d for d in rows('counters.csv') if d['batch']=='finalmetrics'}
names='u3 b32 aw1 av3 ax2'.split()
assert len(counts)==3*2*len(names)
print('# 瓶颈如何随输入变化\n')
print('KDA 按队列归因，每组 24 对 kernel。表中为各列中位数，单位 μs。选择占比按累计路径时间计算，表中的差值按同模式 u3 减去当前版本计算，正数表示省时。HIP event 的[完整调用时间](finalist.md)包含清计数操作，另行测量。\n')
print('| 输入 | 版本 | 路径 | 选择 | 修复 | 选择占比 | 选择省时 | 修复省时 |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for mode in 'CDJIX':
    ref=paths[mode,'u3']
    for name in names:
        r=paths[mode,name]
        assert int(r['pairs'])==24
        times=[float(r[k]) for k in ('span_us','select_us','repair_us')]
        saved=[float(ref[k])-float(r[k]) for k in ('select_us','repair_us')]
        with (ev/'stamps'/mode/(name+'.csv')).open() as f:
            ops=list(csv.DictReader(f))[12:-18]
        assert len(ops)==48
        select=sum(int(x['EndNs'])-int(x['BeginNs']) for x in ops[::2])
        span=sum(int(b['EndNs'])-int(a['BeginNs']) for a,b in zip(ops[::2],ops[1::2]))
        pct=100*select/span
        vals=[mode,name]+[f'{t:.2f}' for t in times]+[f'{pct:.2f}%']+[f'{t:+.2f}' for t in saved]
        print('| '+' | '.join(vals)+' |')
print('\n## 分阶段硬件计数\n')
print('hipprof 分三次采集。每列对应单次 dispatch，读 MiB 由 DTK 的 TCC 请求模型换算。等待计数之间可能重叠，不相加。\n')
for mode in 'CDJ':
    print(f'### {mode}\n')
    print('| 版本 | 阶段 | VMEM 读指令 | 读 MiB | VALU | LDS 指令 | LDS 冲突 | LDS 等待 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for name in names:
        for stage,label in [('ragged','选择'),('repair','修复')]:
            r=counts[mode,name,stage]
            vals=[name,label,f"{int(r['SQ_INSTS_VMEM_RD']):,}",f"{int(r['read_bytes_model'])/2**20:.1f}"]
            vals.extend(f"{int(r[k]):,}" for k in ('SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','SQ_WAIT_INST_LDS'))
            print('| '+' | '.join(vals)+' |')
    print()
print('[KDA 时间戳](evidence/stamps/) · [计数器](evidence/finalmetrics/) · [交互对照](dashboard.html)')
