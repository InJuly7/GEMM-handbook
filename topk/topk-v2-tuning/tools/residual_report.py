"""Signed two-order comparisons against the unmodified compressed-row baseline."""
import json
from pathlib import Path
from statistics import mean,median
import sys
ev=Path(__file__).resolve().parents[1]/'evidence'
file=sys.argv[1] if len(sys.argv)>1 else 'residual'
header,*rows=[json.loads(l) for l in (ev/'verify'/(file+'.jsonl')).read_text().splitlines()]
assert 'pci_bus_id=134,' in header['device'] and len(rows)==12
names=list(header['sha256'])
ref=sys.argv[2] if len(sys.argv)>2 else 'aw1'
last=sys.argv[3] if len(sys.argv)>3 else names[-1]
assert ref in names and last in names
for n,d in header['sha256'].items():
    assert d in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
print('# 压缩后长度、阈值与重复键\n')
print('每组 192 行，长度 65536 减行号。前缀之后是固定平台和末尾正无穷，正负正规桶各三种。起点按距桶上沿的 FP32 排序键数量计。密集组使用 3073 个相邻键，重复组每 16 项仅 1 项随机，误导组只有取样点附近靠近桶上沿。每序 11 轮，运行前后都用 CPU 核验。单位 μs。\n')
print('| 前缀长度 | 起点 | 分布 | '+' | '.join(names)+f' | {last+" " if len(sys.argv)>2 else "末版"}对 {ref} 节时 | 两版最大 A/A 偏差 |')
print('|'+'---:|'*(5+len(names)))
for r in rows:
    a=r['samples_us']
    assert r['checked'] and r['overflow']==r['rows']==192 and list(a)==names
    assert all(len(y)==11 and min(y)>0 for v in a.values() for pair in v for y in pair)
    ms=[median(a[n][0][0]+a[n][1][0]) for n in names]
    g=[1-median(y[0])/median(x[0]) for x,y in zip(a[ref],a[last])]
    noise=max(abs(median(y)/median(x)-1) for n in (ref,last) for x,y in a[n])
    change=f'{mean(g):+.2%}'
    if min(g)<=noise or mean(g)<=.005:
        back=[1-1/(1-u) for u in g]
        change+='↓' if min(back)>noise and mean(back)>.005 else '†'
    width,gap,k=r['setting']
    kind={'ties':'重复','decoy':'误导','dense':'密集'}[k]
    print('| '+' | '.join([str(width),str(gap),kind]+[f'{x:.2f}' for x in ms]+[change,f'{noise:.2%}'])+' |')
print(f'\n↓ 表示稳定回退，† 表示未越过双序噪声和 0.5% 门槛。[原始样本](evidence/verify/{file}.jsonl) · [生成脚本](tools/residual.py)')
