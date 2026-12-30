"""Compare the cost of probing and caching using the same compressed rows."""
import csv
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def table(name):
    with (ev/name).open() as f:
        return list(csv.DictReader(f))
paths={r['version']:r for r in table('critical.csv')}
full={r['version']:r for r in table('timing.csv') if r['mode']=='C' and r['batch']=='r45'}
counts={r['version']:r for r in table('counters.csv') if r['batch']=='p7' and r['stage']=='repair'}
resources={r['library']:r for r in table('verify/resources.csv') if r['stage']=='repair'}
names='aw1 ay0 ay1 ay2 ay3 ay4'.split()
assert list(counts)==names
print('# 压缩行的修复成本 · C\n')
print('同批完整时间来自第 45 轮 HIP event。KDA 路径每版 24 对独立调度，用原始时间戳归因。单位 μs。修复占比按累计时间计算。\n')
print('| 版本 | 完整 | KDA 路径 | 选择 | 修复 | 修复占比 | VGPR | SGPR | 标量溢出 | scratch B |')
print('|---|'+'---:|'*9)
for n in names:
    p,r=paths[n],resources[n]
    assert int(p['pairs'])==24
    times=[full[n]['median_us'],p['span_us'],p['select_us'],p['repair_us']]
    cells=[n]+[f'{float(v):.2f}' for v in times]+[p['repair_pct']+'%',r['vgpr_count'],r['sgpr_count'],r['sgpr_spill_count'],r['private_segment_fixed_size']]
    print('| '+' | '.join(cells)+' |')
print('\n## 修复阶段计数器\n')
print('硬件计数为独立采样，读 MiB 采用 DTK 请求模型，VMEM 读为 wave 指令数。VM 等待与屏障等待不可相加。\n')
print('| 版本 | VMEM 读 | 读 MiB | VALU | LDS 指令 | LDS 冲突 | VM 等待 | 屏障等待 | LDS 等待 |')
print('|---|'+'---:|'*8)
for n in names:
    r=counts[n]
    cells=[n,f"{int(r['SQ_INSTS_VMEM_RD']):,}",f"{int(r['read_bytes_model'])/2**20:.2f}"]
    cells += [f'{int(r[k]):,}' for k in ('SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','SQ_WAIT_CNT_VM','SQ_WAIT_BARRIER','SQ_WAIT_INST_LDS')]
    print('| '+' | '.join(cells)+' |')
print('\n[正逆序](round45.md) · [KDA](evidence/stamps/C/) · [硬件采样](evidence/p7/) · [寄存器元数据](evidence/verify/resources.csv) · [卡 6 独立复测](../topk-v2-select/cross/reports/joint.md)')
