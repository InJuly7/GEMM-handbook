"""Check order balancing and binary identities for the two controlled experiments."""
import hashlib,subprocess,sys
from collections import Counter,defaultdict
from statistics import median,mean
from summarize import samples,ev,root
tag=sys.argv[1]
assert tag in ('lengthgrid','placement')
place=tag=='placement'
base=ev/tag
folder=base/'results'
def hashes(path):
    return {f:h for h,f in (s.split() for s in path.read_text().splitlines())}
if place:
    sums=hashes(folder/'libs.sha256')
    for n in ['ck5','cp5','pad1','pad2','pad3','pad4']:
        assert sums[n+'.so']==sums['alt'+n+'.so']
    assert hashes(folder/'driver.sha256')==hashes(ev/'rotated/driver.sha256')
    names=[f[:-3] for f in sums]
    for suite in ['placement-standard','placement-runs']+[s+'-placement' for s in ('extended-frontier','compact','window','plateaus','repeat')]:
        lines=(base/'verify'/(suite+'.log')).read_text().splitlines()
        assert 'pci_bus_id=134,' in lines[0]
        for n in ['pad1','pad2','pad3','pad4']:
            ok=n+'.so '+sums[n+'.so']+(' 100 calls 39321600 indices ok' if suite.startswith('repeat') else ' ok ')
            assert any(s.startswith(ok) for s in lines),(n,suite)
    rounds=48
    modes='FMPQWCHDJXIZ'
else:
    sums=hashes(base/'manifest')
    names=['ci0','ck5','cq1','cn0','cn3','ct1','ct2','cu0','cu1','cu2']
    assert hashlib.sha256(subprocess.check_output([sys.executable,'-B','tools/lengthgrid.py'],cwd=root)).hexdigest()==sums['driver.cu']
    assert hashlib.sha256((base/'driver.cu').read_bytes()).hexdigest()==sums['driver.cu']
    for n in names:
        assert sums[n+'.so'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    rounds=20
    modes='abcdefghijklm'
    widths=dict(zip(modes,[32,36,40,48,56,64,72,80,96,112,128,160,192]))
def verify(m,order):
    lines=(folder/f'{order}-{m}.log').read_text().splitlines()
    if not place:
        assert lines[1]==f'shape {m} width {widths[m]*1024} rows 432 stride 196612'
    calls,rows=[],defaultdict(list)
    required=432 if not place else 0 if m in 'FMPQW' else 850 if m in 'CHZ' else 856
    for l in lines:
        w=l.split()
        if w and w[0]=='ok':
            assert int(w[2])==required,(m,w)
            calls.append(w[1][2:-3])
        if w and w[0]=='time':
            rows[int(w[2]),int(w[3])].append(w[1][2:-3])
    count=len(names)
    assert sorted(names)==sorted(calls) and len(rows)==2*rounds
    for arm in range(2):
        pos=Counter()
        pred=Counter()
        for t in range(rounds):
            seq=rows[t,arm]
            assert sorted(seq)==sorted(names)
            for i,n in enumerate(seq):
                j=(count-1-i if t//count%2 else i)
                step=(j+1)//2 if j%2 else count-j//2
                assert n==calls[(t+step)%count]
                pos[i,n]+=1
            pred.update(zip(seq,seq[1:]))
        assert len(pos)==count**2 and len(pred)==count*(count-1)
        assert set(pos.values())==set(pred.values())=={rounds//count}
def compare(a,b):
    l,r=data[a],data[b]
    def gain(x,y):return [1-median(v)/median(u) for u,v in zip(x['samples'],y['samples'])]
    ok=lambda v:mean(v)>.005 and min(v)>max(l['noise'],r['noise'])
    f=gain(l,r)
    return f'{mean(f):+.2%}'+(' ↑' if ok(f) else ' ↓' if ok(gain(r,l)) else ' ·')
if place:
    print('# 选择核位置和四项写回的独立对照\n')
    print('每种库加载两份字节相同的副本。原版之间的比较按原库、原到副、副到原、副本四种组合展开。ck5 到 pad1 仅移动选择核位置，pad1 到 cp5 固定选择核指令及位置，改动修复。所有测试先核验结果和队列。[机器码核验](place-code.md)记录实际偏移。\n')
    pick=['ck5','pad1','cp5','pad2','pad3','pad4']
else:
    print('# 等行数等步长的长度扫描\n')
    print('432 行，物理行距固定为 196612 个浮点数。有效长度为表中 Ki 项数乘 1024 再减行号。固定起点 3、前 8192 项分数和末项正无穷，只增减中央平台。每次运行核验 884736 个输出索引、队列与哨兵。\n')
    pick=names
print(f'每序 {rounds} 轮，每轮两份样本，每份为三次调用的平均耗时。核验每库在各位置与有序相邻组合的出现次数。完整时间为两序 A 样本合并中位数，单位 μs。↑ 表示两序都越过 A/A 偏差且平均节时超过 0.5%，交换对照通过记 ↓，其余记 ·。\n')
print('| '+('输入' if place else '最大长度 Ki')+' | '+' | '.join(pick)+' | '+('ck5 → pad1 | pad1 → cp5 | ck5 → cp5' if place else 'cq1 → cn3 | cq1 → ct1 | cq1 → cu0')+' |')
print('|---|'+'---:|'*(len(pick)+3))
all_data={}
for m in modes:
    for order in ('forward','reverse'):verify(m,order)
    data=all_data[m]=samples(folder,m)
    parts=[m if place else str(widths[m])]+[f"{data[n]['values'][2]:.2f}" for n in pick]
    pairs=[('ck5','pad1'),('pad1','cp5'),('ck5','cp5')] if place else [('cq1',n) for n in ('cn3','ct1','cu0')]
    print('| '+' | '.join(parts+[compare(a,b) for a,b in pairs])+' |')
if place:
    for a,b in pairs:
        print(f'\n## {a} → {b}\n')
        print('| 输入 | 原 → 原 | 原 → 副 | 副 → 原 | 副 → 副 | 左库自身 | 右库自身 |')
        print('|---|'+'---:|'*6)
        for m,data in all_data.items():
            p=[(i+a,j+b) for i in ('','alt') for j in ('','alt')]+[(n,'alt'+n) for n in (a,b)]
            print('| '+' | '.join([m]+[compare(x,y) for x,y in p])+' |')
print(f'\n[原始计时](evidence/{tag}/results/) · [复测脚本](tools/{tag}.sh)')
