"""Cross-check matched code, timing orders, and key KDA counters."""
from summarize import samples,ev
from statistics import mean,median
from hashlib import sha256
import csv
peer=ev.parents[1]/'topk-v2-select/staging/early'
hashes={n:k for k,n in (l.split() for l in (peer/'data/build.sha').read_text().splitlines())}
names=['cn0','cn1','cn3','cn5']
for n in ['ci0']+names:
    b='r81' if n=='ci0' else 'r86'
    for l in (ev/b/(n+'.sha')).read_text().splitlines()[:2]:
        h,f=l.split()
        assert hashes[f]==h
    assert sha256((ev.parent/'src'/(n+'.cu')).read_bytes()).hexdigest()==hashes['src/'+n+'.cu']
def change(a,b):
    def gains(x,y):return [1-median(v)/median(u) for u,v in zip(x['samples'],y['samples'])]
    passed=lambda z:min(z)>max(a['noise'],b['noise']) and mean(z)>.005
    g=gains(a,b)
    return f'{mean(g):+.2%}'+(' ↑' if passed(g) else ' ↓' if passed(gains(b,a)) else ' ·')
print('# 提前求解的两卡复核\n')
print('ci0 与四个候选的源码和动态库摘要在卡 4、卡 6 逐项匹配。各列表示相对同卡同批 ci0 的平均节时。↑ 要求平均超过 0.5% 且两序分别超过两库的最大 A/A 偏差，交换对照后通过记 ↓，其余记 ·。\n')
print('| 卡 | 批次 | 每序轮数 | 输入 | cn0 | cn1 | cn3 | cn5 |')
print('|---:|---|---:|---|---:|---:|---:|---:|')
for card,batch,rounds,modes in ((4,'r86',17,'CHIDJ'),(6,'retest',24,'CHIDJPW'),(6,'edge2',12,'abcdefgh')):
    for m in modes:
        d=samples((ev if card==4 else peer/'data')/batch,m)
        assert all(len(x)==rounds for r in d.values() for x in r['samples'])
        print(f"| {card} | {batch} | {rounds} | {m} | "+' | '.join(change(d['ci0'],d[n]) for n in names)+' |')
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
pmc={(r['mode'],r['lib'],r['kernel']):r for r in read(peer/'counts.csv')}
q={(r['version'],r['stage']):r for r in read(ev/'counters.csv') if r['batch']=='p29'}
p=read(peer/'packets.csv')
print('\n## 卡 6 的 KDA 时间和指令\n')
print('C 组两卡的读、写与 LDS 指令数逐项核对。阶段时间取卡 6 的 24 对设备时间戳中位数。a 为短行命中，e、g 为高分不足。\n')
print('| 组 | 版本 | 选择 μs | 修复 μs | 选择读 | 修复读 | 选择 LDS | 修复 LDS |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for m in 'CHIaeg':
    for n in ('ci0','cn3'):
        rows=[r for r in p if r['mode']==m and r['library']==n]
        assert len(rows)==24
        fields=[m,n]+[f"{median(float(r[s+'_ns']) for r in rows)/1000:.2f}" for s in ('select','repair')]
        for key,k in [('vmem_rd','VMEM_RD'),('lds','LDS'),('vmem_wr','VMEM_WR')]:
            for stage in ('select','repair'):
                value=pmc[m,n,stage][key]
                if m=='C':assert value==q[n,'ragged' if stage=='select' else stage]['SQ_INSTS_'+k]
                if key!='vmem_wr':fields.append(value)
        print('| '+' | '.join(fields)+' |')
print('\n[卡 6 临界组定义与原始计数](../topk-v2-select/staging/early/README.md) · [卡 4 分段](early.md)')
