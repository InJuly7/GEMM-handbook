"""Replay the sampling rule for C and H from their input definitions."""
from pathlib import Path
from collections import Counter
import csv
from summarize import ev,samples
def predict(mode,g,threshold):
    seen=Counter()
    hits=0
    for r in range(850):
        pad=3 if mode=='C' else r%4
        n=131072-r
        # The last non-plateau before the middle is at 8191.
        # In H the +inf is one position earlier. Both bounds round inward.
        stop=(n+pad-1-(mode=='H'))&~3
        length=n-stop+((8192+pad+3)&~3)
        pos=[(((2*j+1)*(length//8) if g==4 else (2*j+1)*length//(2*g))+pad)&~3 for j in range(g)]
        points=[p-pad+z for p in pos for z in range(256//g)]
        assert len(set(points))==256 and min(points)>=0 and max(points)<8192
        count=sum(4096-(i*37%3073)<2048 for i in points)
        seen[count]+=1
        hits+=count*length>=threshold*2047
    return min(seen),max(seen),hits
def read(name):
    with (ev/name).open() as f:
        yield from csv.DictReader(f)
pmc={r['version']:r for r in read('counters.csv') if r['batch']=='p18' and r['stage']=='repair'}
paths={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
print('# 采样间距与覆盖门槛\n')
print('按测试驱动的分数和压缩边界在 CPU 重放。前 8192 项中，第 i 项距桶上沿 4096 − (37i mod 3073) 个键。距上沿小于 2048 计一次命中。256 个样本的命中数乘以压缩后行长，至少为门槛系数乘以 2047 时通过。表中通过数为预测，硬件计数和 KDA 时间来自 C 的独立实测。\n')
print('| 版本 | 窗数 | 系数 | C 命中 | C 通过 | H 命中 | H 通过 | 修复读指令 | 修复写指令 | 修复 LDS 冲突 | 修复 μs |')
print('|---|'+'---:|'*10)
for n,g,t in zip(['bs3']+[f'by{i}' for i in range(7)],(4,8,16,32,64,64,64,16),(128,128,128,128,128,256,288,288)):
    cells=[n,str(g),str(t)]
    for mode in 'CH':
        a,b,h=predict(mode,g,t)
        cells+=[f'{a}–{b}' if a!=b else str(a),str(h)]
    assert paths[n]['pairs']=='24'
    cells+=[pmc[n][k] for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_LDS_BANK_CONFLICT')]
    print('| '+' | '.join(cells+[f"{float(paths[n]['repair_us']):.2f}"])+' |')
print('\n只改变门槛的 by1 与 by6 在 C 上预测分别通过 850 行和 0 行。by6 每行多 36 条读指令和 53 条写指令，修复耗时多 82.24 μs。选择阶段分别是 290.72 和 292.32 μs。用 64 窗的 by5 同样提高门槛，但 C 的全部 850 行仍能通过。\n')
print('[边界实验](edge4.md) · [分布变化](residual-spread.md) · [常规计时](round71.md) · [硬件计数](evidence/p18/) · [KDA](evidence/paths.csv)')
