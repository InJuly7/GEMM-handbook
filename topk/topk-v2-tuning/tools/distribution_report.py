"""Summarize the dependence of the upper-edge histogram on score distribution."""
from pathlib import Path
from statistics import median,mean
import json,sys
ev=Path(__file__).resolve().parents[1]/'evidence'
file=sys.argv[1] if len(sys.argv)>1 else 'distribution'
target={'guarded':'at4','distribution':'am0','prefix':'au5','granularity':'aw3','edge-final':'aw1','edge-probe':'az3'}[file]
header,*rows=[json.loads(l) for l in (ev/'verify'/(file+'.jsonl')).read_text().splitlines()]
assert len(rows)==8
names=list(header['sha256'])
for n,d in header['sha256'].items():
    assert d in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
print('# 桶内位置敏感性\n')
print('192 行，长度从 65536 递减。正、负桶各三种，所有行都需修复。起点是分数到所在桶最高 FP32 键的最小距离，宽度以 FP32 排序键为单位。步长 16 时只保留每第 16 个随机值，其余值填在区间下端。每行末尾另有一个正无穷。每个版本每序 9 轮，单位为 μs。\n')
print('| 起点 | 宽度 | 步长 | '+' | '.join(names)+f' | {target} 相对 ak2 节时 | 最大 A/A 偏差 |')
print('|'+'---:|'*(5+len(names)))
for r in rows:
    assert r['checked'] and r['overflow']==r['rows']==192
    a=r['samples_us']
    assert list(a)==names
    assert all(len(y)==9 and min(y)>0 for series in a.values() for arm in series for y in arm)
    m=[median(a[n][0][0]+a[n][1][0]) for n in names]
    gain=mean(1-median(v[0])/median(b[0]) for v,b in zip(a[target],a['ak2']))
    noise=max(abs(median(y)/median(x)-1) for series in a.values() for x,y in series)
    print('| '+' | '.join(list(map(str,r['setting']))+[f'{v:.2f}' for v in m]+[f'{gain:+.2%}',f'{noise:.2%}'])+' |')
print(f'\n[原始样本](evidence/verify/{file}.jsonl) · [输入生成器](tools/distribution.py)')
