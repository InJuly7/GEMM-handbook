"""Pair original libraries and byte-identical copies in the same balanced schedule."""
from statistics import median,mean
from summarize import samples,ev
folder=ev/'mirrors'
libs={f:h for h,f in (s.split() for s in (folder/'libs.sha256').read_text().splitlines())}
orig=('bs3','cc3','ci0','ci2')
for n in orig:
    assert libs[n+'.so']==libs['alt'+n+'.so']
    assert libs[n+'.so'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
assert 'same ragged assembly region' in (ev/'verify/issue-select.txt').read_text()
print('# 二进制副本与调用位置复测\n')
print('每个库复制一次，分别加载。正反两序各 48 轮。表中左四列分别是原库到自身副本，右四列是 bs3 和 ci0 各选一个副本的四种配对。每项在两序均超过两库的 A/A 偏差且平均节时超过 0.5% 时记 ↑，交换对照通过时记 ↓。\n')
print('| 输入 | bs3 | cc3 | ci0 | ci2 | 原 → 原 | 原 → 副 | 副 → 原 | 副 → 副 |')
print('|---|'+'---:|'*8)
for m in 'PWCHDJZFAQ':
    d=samples(folder,m)
    def compare(a,b):
        l,r=d[a],d[b]
        gains=[1-median(y)/median(x) for x,y in zip(l['samples'],r['samples'])]
        back=[1-median(x)/median(y) for x,y in zip(l['samples'],r['samples'])]
        ok=lambda v:mean(v)>.005 and min(v)>max(l['noise'],r['noise'])
        return f'{mean(gains):+.2%}'+(' ↑' if ok(gains) else ' ↓' if ok(back) else ' ·')
    pairs=[(n,'alt'+n) for n in orig]+[(a+'bs3',b+'ci0') for a in ('','alt') for b in ('','alt')]
    print('| '+' | '.join([m]+[compare(a,b) for a,b in pairs])+' |')
print('\n来源包括[轮换核验](mirrors-rotation.md)、[选择核汇编核验](evidence/verify/issue-select.txt)与[原始记录](evidence/mirrors/)。')
