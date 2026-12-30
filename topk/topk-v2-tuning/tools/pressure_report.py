"""Join the same three families of clean KDA paths, HCU dispatches and ordinary timing."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
def read(filename):
    with (ev/filename).open() as f:
        return list(csv.DictReader(f))
paths={(d['mode'],d['version']):d for d in read('paths.csv')}
counts={(d['mode'],d['version']):d for d in read('counters.csv') if d['batch']=='scalar' and d['stage']=='repair'}
timing={(d['mode'],d['version']):d for d in read('timing.csv') if d['batch']=='pressure'}
reg={d['library']:d for d in read('verify/resources.csv') if d['stage']=='repair'}
print('# 同一算法改变标量寄存器上限\n')
print('完整调用采自 HIP event，选择、修复为独立的 ROCProfiler 时间戳经 KDA 归因后取中位数。单位为 μs。硬件计数为单次修复，MiB 采用 DTK 读请求模型。不同测量进程的数据不能直接相加。\n')
print('| 组 | 版本 | 完整 | 选择 | 修复 | 修复占比 | SGPR | VGPR | VMEM 读 | 读 MiB | VALU | LDS 冲突 |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for mode in 'CDJ':
    for name in ['an2','aq1','ar1']:
        k=mode,name
        r,c,t,s=reg[name],counts[k],timing[k],paths[k]
        assert int(s['pairs'])==24
        vals=[mode,name]+[f'{float(x):.2f}' for x in (t['median_us'],s['select_us'],s['repair_us'])]+[
            s['repair_pct']+'%',r['sgpr_count'],r['vgpr_count'],c['SQ_INSTS_VMEM_RD'],
            f"{int(c['read_bytes_model'])/2**20:.1f}",c['SQ_INSTS_VALU'],c['SQ_LDS_BANK_CONFLICT']]
        print('| '+' | '.join(vals)+' |')
print('\n[计时复测](pressure.md) · [寄存器元数据](resources.md) · [KDA 原始时间戳](evidence/stamps/) · [硬件计数](evidence/scalar/)')
