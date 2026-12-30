"""Compare a new candidate over both launch orders and independent input families."""
from statistics import mean, median
from summarize import samples,ev
import sys
folder=ev/sys.argv[1]
modes=sys.argv[2]
candidate=sys.argv[3]
baseline=sys.argv[4:]
print('# 扩展回归 · '+candidate)
print()
print('计时单位为 μs。每项分别对正序与逆序的 A 样本取中位数，再平均两序的节时比例。若有一序未超过 A/A 噪声，或平均节时不超过 0.5%，标记为 †。')
print()
if folder.name=='r49':
    print('**正逆序整批漂移。** C 的 aw1 正序 466.67 μs，逆序 512.43 μs，其他库方向一致。合并中位数仅作存档，不能据此比较不同批次的绝对时间。请同时查看[同组 31 轮复测](guard-repeat.md)。\n')
if folder.name=='confirm':
    print('A 的正序全组抖动，i2 最慢样本超过 2 ms。保留本批原始结果，判断 A 时使用[独立 41 轮复测](redo.md)。\n')
directional=folder.name in {'finalist','recheck','r45','r46','r47','r48','r49','r50','r51','r52','r53','r54','grouped','prefetch','r55','r56','r57','r58','r59','r60','r61','r62','r63','r64','r65','r66','r67','r68','r69','r70','r71','r72','r73','r74','r75','r76','r77','r78','r79','r80','r81','r82','r83','r84','r85','r86','r87','r88','r89','r90','r91','r92','r93','r94','r95','r96','r97','packing','general','livetest','earlytest','choice','mirrors','scatter','twins','assembly','compact','tilerepeat','guardrepeat'}
if directional:
    print('↓ 表示交换对照后，两序都确认候选更慢，且换回对照平均能省时超过 0.5%。其余未达标的比较保留 †。\n')
print('| 组 | '+' | '.join(baseline+[candidate,'正序','逆序']+['对 '+b for b in baseline])+' |')
print('|'+'---:|'*(len(baseline)*2+4))
wins=[0]*len(baseline)
losses=[[] for b in baseline]
for m in modes:
    d=samples(folder,m)
    v=d[candidate]
    rates=[]
    for i,b in enumerate(baseline):
        p=d[b]
        gains=[1-median(y)/median(x) for x,y in zip(p['samples'],v['samples'])]
        ok=min(gains)>max(p['noise'],v['noise']) and mean(gains)>0.005
        wins[i]+=int(ok)
        rev=[1-median(x)/median(y) for x,y in zip(p['samples'],v['samples'])]
        lost=min(rev)>max(p['noise'],v['noise']) and mean(rev)>0.005
        if lost: losses[i].append(m)
        rates.append(f'{mean(gains):+.2%}'+('' if ok else '↓' if directional and lost else '†'))
    times=[d[n]['values'][2] for n in baseline+[candidate]]+v['values'][:2]
    print('| '+m+' | '+' | '.join([f'{x:.2f}' for x in times]+rates)+' |')
print()
print('在 '+str(len(modes))+' 组输入中，'+ '，'.join('相对 '+b+' 有 '+str(w)+' 组稳定提速' for b,w in zip(baseline,wins))+'。')
print()
if directional:
    print('| 基准 | 稳定提速 | 未分出 | 稳定回退 | 回退组 |')
    print('|---|---:|---:|---:|---|')
    for b,w,l in zip(baseline,wins,losses):
        print('|',b,'|',w,'|',len(modes)-w-len(l),'|',len(l),'|','、'.join(l) or '无','|')
    print()
print(f'[原始样本](evidence/{folder.name}/) · [指标表](evidence/timing.csv) · [输入说明](README.md#输入字母)')
