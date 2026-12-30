"""Match assembly metadata to binary records and compare scalar budgets in the same run."""
import csv
from pathlib import Path
from summarize import ev,samples
from statistics import median,mean

meta={}
with (ev/'verify/resources.csv').open() as f:
    for r in csv.DictReader(f):
        d=ev/r['batch']/(r['library']+'.sha')
        assert d.read_text().splitlines()[2].split()[0]==r['isa_sha256']
        meta[r['library'],r['stage']]=r

def counts(name,field):
    return '/'.join(meta[name,s][field] for s in ('ragged','repair'))

print('# 标量寄存器上限实验\n')
print('同一字母序列内对照同批父版。资源列按选择 / 修复排列，取自编译器的设备汇编元数据。大于零的标量溢出计数可与零 scratch 同时出现。不能把编译参数直接当成实际占用。† 表示某一方向未超过 A/A 偏差或平均节时不足 0.5%。\n')
print('| 批次 | 对照 | SGPR | SGPR spill | VGPR | scratch B | C | D | J | I | X | F |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for folder,prefix in [('r37','aq'),('r38','ar')]:
    parents=['ak2','an2','ap0','ap1','ap2']
    if prefix=='aq': parents+=['am0']
    d={m:samples(ev/folder,m) for m in 'CDJIXF'}
    for i,parent in enumerate(parents):
        child=prefix+str(i)
        cols=[folder,f'{parent} → {child}']
        for key in ('sgpr_count','sgpr_spill_count','vgpr_count','private_segment_fixed_size'):
            a,b=counts(parent,key),counts(child,key)
            cols.append(f'{a} → {b}' if a!=b else a)
        for m,results in d.items():
            a,b=results[parent],results[child]
            gains=[1-median(y)/median(x) for x,y in zip(a['samples'],b['samples'])]
            ok=min(gains)>max(a['noise'],b['noise']) and mean(gains)>.005
            cols.append(f'{mean(gains):+.2%}'+('' if ok else '†'))
        print('| '+' | '.join(cols)+' |')
print('\n第 37 轮 C 正序出现整批偏快的现象。保留两序记录，另对 u3、an2、aq1、ar1 做[独立 31 轮复测](pressure.md)。')
print('\n[资源与汇编摘要](evidence/verify/resources.csv) · [计时记录](evidence/timing.csv)')
