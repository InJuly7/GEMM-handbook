"""Use only matched, same-batch library pairs. No pooling of absolute times."""
import csv
from collections import defaultdict,Counter
from statistics import median,mean
from summarize import samples,ev
from functools import lru_cache
index=defaultdict(set)
with (ev/'timing.csv').open() as f:
    for row in csv.DictReader(f):
        index[row['version'],row['mode']].add(row['batch'])
samples=lru_cache(None)(samples)
def compare(folder,m,a,b):
    group=samples(ev/folder,m)
    l,r=group[a],group[b]
    noise=max(l['noise'],r['noise'])
    pairs=[(median(x),median(y)) for x,y in zip(l['samples'],r['samples'])]
    gains=[1-y/x for x,y in pairs]
    back=[1-x/y for x,y in pairs]
    passes=lambda v:min(v)>noise and mean(v)>.005
    return mean(gains),'↑' if passes(gains) else '↓' if passes(back) else '·'
print('# 同一对版本在不同批次的结果\n')
print('每个批次只比较同批、同输入的两个库。分别算正序和逆序的中位数节时，再平均。两序都超过本批两库最大的 A/A 偏差、均值超过 0.5% 记 ↑，交换分母也成立的回退记 ↓，其余 ·。同一张卡上的重复实验不代表独立设备。\n')
for a,b in [('bn4','bs3'),('bs3','bv0'),('bs3','bw2'),('bs3','bw3'),('bs3','bz2'),('bs3','bz4'),('bs3','ca5'),('bv0','ca5'),('bs3','cc3'),('cc3','ci0'),('bs3','ci0'),('ci0','ci2'),('ci0','ck5'),('ck3','ck5')]:
    groups=sorted(index[a,'C']&index[b,'C'])
    if len(groups)<2:continue
    print(f'## {b} 相对 {a}\n')
    print('| 输入 | '+' | '.join(groups)+' | 中位节时 | 提速 / 未分出 / 回退 |')
    print('|---|'+'---:|'*(len(groups)+2))
    for m in 'CHLDJXFIZ':
        records=[compare(g,m,a,b) if g in index[a,m]&index[b,m] else None for g in groups]
        rates=[r[0] for r in records if r]
        if len(rates)<2:continue
        counts=Counter(r[1] for r in records if r)
        cells=[f'{r[0]:+.2%} {r[1]}' if r else '—' for r in records]
        print('| '+' | '.join([m]+cells+[f'{median(rates):+.2%}',' / '.join(str(counts[v]) for v in '↑·↓')])+' |')
    print()
print('[逐序中位数](evidence/timing.csv) · [相同二进制的对照](twins.md) · [交互看板](dashboard.html)')
