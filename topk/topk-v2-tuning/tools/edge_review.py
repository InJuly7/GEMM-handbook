"""Check the imported edge experiment and both orders before computing comparisons."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict
import hashlib,subprocess,sys
root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
digests={k:h for h,k in [s.split() for s in (ev/'verify/edge4.sha256').read_text().splitlines()]}
assert hashlib.sha256(subprocess.check_output([sys.executable,'-B','tools/edge_driver.py'],cwd=root)).hexdigest()==digests['edge4.py']
assert hashlib.sha256((root.parent/'topk-v2/acceptance/check_outputs.py').read_bytes()).hexdigest()==digests['acceptance/check_outputs.py']
lines=iter((ev/'verify/edge4.log').read_text().splitlines())
head=next(lines)
assert 'pci_bus_id=134,' in head and 'gfx938' in head
names=['bn4','bs3']+[f'by{i}' for i in range(7)]
for n in names:
    name,h=next(lines).split()
    assert n==name and h in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+name+'.sha')}
print('# 探测位置移动的边界测试\n')
print('沿用[6 号卡的输入与核验](../topk-v2-select/cross/tools/probe_edge.py)，只改设备和库列表。每批 432 行，压缩后 8196 项，需要 2047 个同桶结果。上沿只有 2046 项时应放弃窗口，3072 项时可走缓存。所有输出对照 NumPy 稳定排序，并核验压缩标记。每序 13 轮，时间单位 μs。\n')
print('| 第 32 个命中 | 上沿项数 | 旧探测通过 | 对齐后通过 | '+' | '.join(names)+' |')
print('|'+'---:|'*(4+len(names)))
allrows=[]
for mode,label,votes in [('old','原窗口尾',(432,108)),('new','对齐窗口头',(0,324)),('both','重叠区',(432,432)),('neither','两者之外',(0,0))]:
    for count in (2046,3072):
        data=defaultdict(list)
        assert next(lines).split()==['checked',mode,str(count),*map(str,votes),str(432*2048)]
        for o,libs in enumerate((names,names[::-1])):
            for t in range(13):
                for a in range(2):
                    arm=(a+t)%2
                    for n in libs:
                        *meta,val=next(lines).split()
                        assert meta==['time',mode,str(count),str(o),str(t),str(arm),n] and float(val)>0
                        data[n,o,arm].append(float(val))
        ms=[median(data[n,0,0]+data[n,1,0]) for n in names]
        print('| '+' | '.join([label,str(count),*map(str,votes)]+[f'{x:.2f}' for x in ms])+' |')
        allrows.append(data)
assert next(lines,None) is None
print('\n## 两序都通过噪声和 0.5% 门槛的组数\n')
print('| 相对 bs3 | 稳定提速 | 未分出 | 稳定回退 |')
print('|---|---:|---:|---:|')
for n in names[2:]:
    wins=losses=0
    for d in allrows:
        noise=max(abs(median(d[lib,i,1])/median(d[lib,i,0])-1) for i in (0,1) for lib in (n,'bs3'))
        ratio=[median(d[n,i,0])/median(d['bs3',i,0]) for i in (0,1)]
        ok=lambda x:min(x)>noise and mean(x)>.005
        wins+=ok([1-r for r in ratio])
        losses+=ok([1-1/r for r in ratio])
    print(f'| {n} | {wins} | {8-wins-losses} | {losses} |')
print('\n[原始对照](evidence/verify/edge4.log) · [常规输入](round71.md) · [分数分布](residual-spread.md)')
