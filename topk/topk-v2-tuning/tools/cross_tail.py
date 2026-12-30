"""Recompute partial-vector effects within each card and each ordering."""
from summarize import samples,ev
from statistics import mean,median
from hashlib import sha256
peer=ev.parents[1]/'topk-v2-select/staging/tail/data'
hashes={n:k for k,n in (l.split() for l in (peer/'build.sha').read_text().splitlines())}
for n,b in [('ck5','r83'),('ck3','r83'),('ci0','r81'),('bs3','r65')]:
    for l in (ev/b/(n+'.sha')).read_text().splitlines()[:2]:
        h,f=l.split()
        assert hashes[f]==h
    assert sha256((ev.parent/'src'/(n+'.cu')).read_bytes()).hexdigest()==hashes['src/'+n+'.cu']
meta={}
for line in (peer/'meta.log').read_text().splitlines():
    m,v,*rest=line.split()
    meta[m,v]=tuple(map(int,rest))
def change(a,b):
    gain=[1-median(v)/median(u) for u,v in zip(a['samples'],b['samples'])]
    back=[1-median(u)/median(v) for u,v in zip(a['samples'],b['samples'])]
    passed=lambda z:min(z)>max(a['noise'],b['noise']) and mean(z)>.005
    return f'{mean(gain):+.2%}'+(' ↑' if passed(gain) else ' ↓' if passed(back) else ' ·')
print('# 两张卡的末批向量处理\n')
print('卡 4 和卡 6 的 bs3、ci0、ck3、ck5 源码与动态库摘要分别一致。ck3 在 ci0 上跳过整组已越界的向量。ck5 再去掉固定写零的第四段。比较按两序节时均值，↑ 要求超过 0.5% 且每序超过两库的最大 A/A 偏差，交换对照通过记 ↓，其余记 ·。\n')
print('| 卡 | 批次 | 每序轮数 | 输入 | bs3 → ck5 | ci0 → ck3 | ci0 → ck5 | ck3 → ck5 |')
print('|---:|---|---:|---|---:|---:|---:|---:|')
for card,batch,rounds,modes in ((4,'r83',17,'CHDLJFIZX'),(6,'standard',24,'CHDJPWLZF'),(6,'retest',36,'CH')):
    for m in modes:
        d=samples((ev if card==4 else peer)/batch,m)
        assert all(len(x)==rounds for r in d.values() for x in r['samples'])
        print(f"| {card} | {batch} | {rounds} | {m} | "+' | '.join(change(d[a],d[b]) for a,b in
                    [('bs3','ck5'),('ci0','ck3'),('ci0','ck5'),('ck3','ck5')])+' |')
print('\n## 卡 6 有效长度边界\n')
print('每组 432 行。含对齐填充的有效长度由选择阶段输出的头部复核。各行末尾另有一个正无穷。超过 12288 项后直接走通用路径。时间为两序合并中位数，单位 μs。\n')
print('| 组 | 前缀内高分数 | 有效长度 | ci0 | ck3 | ck5 | ci0 → ck5 |')
print('|---|---:|---:|---:|---:|---:|---:|')
for i,m in enumerate('abcdefgh'):
    d=samples(peer/'edges',m)
    low=(8189,8193,12285,12289)[i%4]
    for v in ('ci0','ck3','ck5'):
        assert meta[m,v]==(low,low+3,432*int(low<=8192),432*int(low<=12288),884736)
        assert all(len(z)==24 for z in d[v]['samples'])
    print(f'| {m} | {2047 if i<4 else 1536} | {low}–{low+3} | '+' | '.join(f"{d[v]['values'][2]:.2f}" for v in ('ci0','ck3','ck5'))+' | '+change(d['ci0'],d['ck5'])+' |')
print('\n[卡 4 计数](partial.md) · [卡 4 长度扫描](residual-partial.md) · [卡 6 原始测量](../topk-v2-select/staging/tail/README.md) · [复算脚本](tools/cross_tail.py)')
