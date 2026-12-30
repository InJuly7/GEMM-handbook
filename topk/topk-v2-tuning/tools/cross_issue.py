"""Independently recompute matched comparisons from both cards' raw orders."""
from summarize import samples,ev
from statistics import mean,median
from hashlib import sha256
import re,csv,gzip
work=ev.parents[1]/'topk-v2-select/staging'
peer=work/'ahead'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def hashes(p):
    return {n:d for d,n in (line.split() for line in p.read_text().splitlines())}
def sig(code):
    return {a:sha256(b.encode()).hexdigest() for a,b in re.findall(
        r'Begin function \S*topk_(ragged|repair)_kernel.*?\n(.*?)End function',code,re.S)}
meta=hashes(peer/'data/build.sha')
pairs={'bs3':'r65','cc3':'r75','ci0':'r81','ci2':'r81'}
alias={'ci2':'g24'}
asm={(r['library'],r['stage']):r['sha256'] for r in read(peer/'isa.csv')}
fixed=set()
for n,b in pairs.items():
    other=alias.get(n,n)
    data=hashes(ev/b/(n+'.sha'))
    src=(ev.parent/'src'/(n+'.cu')).read_bytes()
    src2=(work/'src'/(other+'.cu')).read_bytes()
    assert sha256(src).hexdigest()==data['src/'+n+'.cu']
    assert sha256(src2).hexdigest()==meta['src/'+other+'.cu']
    assert src.splitlines()[3:]==src2.splitlines()[3:]
    if n==other:
        assert src==src2 and data[n+'.so']==meta[other+'.so']
    body=gzip.decompress((ev/'selector'/(n+'.s.gz')).read_bytes())
    assert sha256(body).hexdigest()==data[n+'.s']
    digest=sig(body.decode())
    assert set(digest)=={'ragged','repair'}
    fixed.add(digest['ragged'])
    if n!='bs3':
        assert digest==sig(gzip.open(peer/'data/isa'/(other+'.s.gz'),'rt').read())
        assert all(asm[other,k]==v for k,v in digest.items())
assert len(fixed)==1
print('# 两张卡的提前读取与向量写回复核\n')
print('从[卡 4](evidence/general/)和[卡 6](../topk-v2-select/staging/ahead/README.md)正反序样本重新计算。bs3、cc3、ci0 的源文件和动态库 SHA256 分别相同。卡 4 的 ci2 与卡 6 的 g24 开头注释不同，两个设备函数的汇编正文分别相同。四版的选择核汇编正文一致。\n')
print('按各序 A 样本的中位数计算节时，再平均两序。两序都超过该对的最大 A/A 偏差且平均超过 0.5% 时记 ↑，交换对照成立记 ↓，其余记 ·。各卡各批独立判定。\n')
def compare(a,b):
    x,y=a['samples'],b['samples']
    gain=[1-median(v)/median(u) for u,v in zip(x,y)]
    back=[1-median(u)/median(v) for u,v in zip(x,y)]
    passed=lambda z:min(z)>max(a['noise'],b['noise']) and mean(z)>.005
    return f'{mean(gain):+.2%}'+(' ↑' if passed(gain) else ' ↓' if passed(back) else ' ·')
print('| 卡 | 批次 | 每序轮数 | 输入 | bs3 → ci0 | cc3 → ci0 | ci0 → 宽写回 |')
print('|---:|---|---:|---|---:|---:|---:|')
for card,batch,rounds,modes in ((4,'r81',17,'CHDJZ'),(4,'general',24,'CHDJZ'),(6,'standard',32,'CHDJZ'),(6,'retest',48,'CH'),(6,'mixed',24,'abeflm')):
    for m in modes:
        d=samples((ev if card==4 else peer/'data')/batch,m)
        wide='ci2' if card==4 else 'g24'
        assert all(len(x)==rounds for r in d.values() for x in r['samples'])
        print(f"| {card} | {batch} | {rounds} | {m} | "+' | '.join(compare(d[a],d[b]) for a,b in
                    [('bs3','ci0'),('cc3','ci0'),('ci0',wide)])+' |')
print('\n## KDA 修复时间，μs\n')
print('每格只使用该卡、该输入、该版本的 24 对时间戳。不同驱动的时间不作跨卡节时计算。\n')
print('| 卡 | 组 | bs3 | cc3 | ci0 | 宽写回 |')
print('|---:|---|---:|---:|---:|---:|')
paths={(r['version'],r['mode']):r for r in read(ev/'paths.csv')}
raw=read(peer/'packets.csv')
for m in 'CDJ':
    for card in (4,6):
        cols=[]
        for n in pairs:
            if card==4:
                assert paths[n,m]['pairs']=='24'
                med=float(paths[n,m]['repair_us'])
            else:
                v=[r for r in raw if r['mode']==m and r['library']==alias.get(n,n)]
                assert len({r['index'] for r in v})==len(v)==24
                med=median(float(r['repair_ns']) for r in v)/1000
            cols.append(f'{med:.2f}')
        print(f'| {card} | {m} | '+' | '.join(cols)+' |')
print('\n[输入定义](hot.md) · [卡 4 分段](evidence/paths.csv) · [卡 6 分段](../topk-v2-select/staging/ahead/packets.csv) · [复算脚本](tools/cross_issue.py)')
