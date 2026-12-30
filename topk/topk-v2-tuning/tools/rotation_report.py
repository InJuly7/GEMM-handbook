"""Verify actual launch permutations, transition frequencies and per-position costs."""
import csv
from collections import Counter,defaultdict
from statistics import median,mean
import subprocess,hashlib,sys
from pathlib import Path
from summarize import ev,samples

root=ev.parent
scatter=sys.argv[1:] in (['scatter'],['packing'],['general'],['livetest'],['earlytest'],['choice'])
mirror=sys.argv[1:]==['mirrors']
twins=mirror or sys.argv[1:]==['twins']
joint=sys.argv[1:]==['assembly']
folder=ev/(sys.argv[1] if scatter or mirror else 'twins' if twins else 'assembly' if joint else 'rotated')
size,repeats=(12,2) if scatter else (8,6) if twins else (10,2) if joint else (12,4)
rounds=size*repeats
modes='PWCHDJZFAQ' if mirror else 'QFMSPWCHAD' if twins else 'CAORTFSMPUNIDJHZLXYKQVW' if joint or scatter else 'CHLDJX'
def hashes(file):
    return {p:h for h,p in (s.split() for s in (folder/file).read_text().splitlines())}
host=hashes('driver.sha256')
for p in ('tools/balanced.py','src/ay3.cu'):
    assert hashlib.sha256((root/p).read_bytes()).hexdigest()==host[p]
assert hashlib.sha256(subprocess.check_output([sys.executable,'-B','tools/balanced.py'],cwd=root)).hexdigest()==host['schedule/driver.cu']
libs=hashes('libs.sha256')
names=[Path(n).stem for n in libs]
for f,h in libs.items():
    if mirror and f.startswith('alt'):
        assert h==libs[f[3:]]
        continue
    if twins and f.startswith('twin'):
        assert h==libs[f.replace('twin','bn')]
        continue
    assert h in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+Path(f).stem+'.sha')}

def verify(m,order):
    rows=defaultdict(list)
    calls=[]
    for line in (folder/(order+'-'+m+'.log')).read_text().splitlines():
        w=line.split()
        if not w: continue
        if w[0]=='ok': calls.append(Path(w[1]).stem)
        if w[0]=='time': rows[int(w[2]),int(w[3])].append((Path(w[1]).stem,float(w[4])))
    n=len(calls)
    assert n==len(names)==size and sorted(calls)==sorted(names)
    assert len(rows)==rounds*2
    cells=defaultdict(list)
    for arm in (0,1):
        count=Counter()
        transitions=Counter()
        for t in range(rounds):
            batch=rows[t,arm]
            seq=[k for k,v in batch]
            assert sorted(seq)==sorted(calls)
            transitions.update(zip(seq,seq[1:]))
            for i,(k,v) in enumerate(batch):
                j=n-1-i if (t//n)%2 else i
                step=(j+1)//2 if j%2 else n-j//2
                assert k==calls[(t+step)%n]
                count[k,i]+=1
                if arm==0: cells[k,i].append(v)
        assert len(count)==n*n and set(count.values())=={repeats}
        assert len(transitions)==n*(n-1) and set(transitions.values())=={repeats}
    return cells

base='bs3' if folder.name in ('packing','general','mirrors','livetest','earlytest','choice') else 'ay3'
print('# 轮换计时位置\n')
print(f'正序和逆序分别加载 {size} 个独立库，每序 {rounds} 轮。每轮用 Williams 设计轮换运行位置，计时仍为三次调用的均值。验证逐条输出后，每序每个版本在各位置都有 {repeats} 个 A 样本和 {repeats} 个 A′ 样本，每个不同版本的有序相邻组合在同一轮内累计各出现 {repeats} 次。\n')
print(f'完整时间为两序 A 样本的合并中位数，单位 μs。节时分别按每序中位数相对 {base} 计算。位置配对先在每个位置取中位数，再对 {size*2} 个节时比例取中位数，仅作敏感性检查。判定要求两序均超过同版 A/A 偏差且平均节时超过 0.5%，反向也单独检查。\n')
for m in modes:
    pairs=[verify(m,x) for x in ('forward','reverse')]
    d=samples(folder,m)
    ref=d[base]
    print('## '+m+'\n')
    print('| 版本 | 完整 | 正序节时 | 逆序节时 | 位置配对 | 最大 A/A | 判定 |')
    print('|---|---:|---:|---:|---:|---:|---|')
    for n in sorted(names,key=lambda n:d[n]['values'][2]):
        v=d[n]
        noise=max(ref['noise'],v['noise'])
        g=[1-median(y)/median(x) for x,y in zip(ref['samples'],v['samples'])]
        b=[1-median(x)/median(y) for x,y in zip(ref['samples'],v['samples'])]
        pos=median(1-median(c[n,i])/median(c[base,i]) for c in pairs for i in range(size))
        passed=lambda x:mean(x)>.005 and min(x)>noise
        state='对照' if n==base else '提速' if passed(g) else '回退' if passed(b) else '未分出'
        print(f"| {n} | {v['values'][2]:.2f} | {g[0]:+.2%} | {g[1]:+.2%} | {pos:+.2%} | {noise:.2%} | {state} |")
    print()
print(f'[轮换驱动生成器](tools/balanced.py) · [原始样本](evidence/{folder.name}/)')
