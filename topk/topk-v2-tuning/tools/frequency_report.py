"""Validate frequency voting against paired probes and score-preserving swaps."""
import json,math,sys
from pathlib import Path
from statistics import mean,median
ev=Path(__file__).resolve().parents[1]/'evidence'
conditional=sys.argv[1:2]==['conditional']
file='conditional' if conditional else 'frequency'
h,*rows=map(json.loads,(ev/f'verify/{file}.jsonl').read_text().splitlines())
names=['bt2','bx1','cd0','cd1','cd2','cd3'] if conditional else ['bt0','bt2','bx0','bx1','bx2','bx3']
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device'] and list(h['sha256'])==names
for n,v in h['sha256'].items():
    assert v==(ev/('r66' if n.startswith('bt') else 'r76' if n.startswith('cd') else 'r70')/(n+'.sha')).read_text().splitlines()[1].split()[0]
assert [r['case'] for r in rows]==['base','local','double','octet','all']
candidate=sys.argv[2] if len(sys.argv)>2 else 'cd1' if conditional else 'bx1'
print('# 稀疏长行的频次投票\n')
print('沿用[固定分值集合的五组扰动](phase.md)。每格为进入列表的行数及耗时中位数（μs）。每库每组校验 294912 个索引。两种加载顺序各 24 轮，每轮两份样本，每份连续 3 次。\n')
print('| 输入 | '+' | '.join(names)+f' | {candidate} 对 bt2 正序 | 逆序 | 噪声 | 结论 |')
print('|---|'+'---:|'*10)
for r in rows:
    assert r['checked'] and list(r['records'])==list(r['samples'])==names
    cells=[]
    noise={}
    times={}
    for n in names:
        q=r['records'][n]
        assert q['lib']==n and q['indices']==294912 and q['exact'] and q['missed'] in ([],[0])
        assert q['counts']==({'list':144} if not q['missed'] else {'list':143,'generic':1})
        data=r['samples'][n]
        assert len(data)==2 and all(len(g)==2 for g in data)
        assert all(len(v)==24 and all(math.isfinite(t) and t>0 for t in v) for g in data for v in g)
        noise[n]=max(abs(median(y)/median(x)-1) for x,y in data)
        times[n]=[median(x) for x,y in data]
        cells.append(f"{q['counts']['list']} / {median(data[0][0]+data[1][0]):.2f}")
    a,b='bt2',candidate
    e=max(noise[a],noise[b])
    rates=[1-y/x for x,y in zip(times[a],times[b])]
    rev=[1-y/x for x,y in zip(times[b],times[a])]
    win=lambda v:min(v)>e and mean(v)>.005
    print('| '+' | '.join([r['case']]+cells+[f'{v:+.2%}' for v in rates]+[f'{e:.2%}','提速' if win(rates) else '回退' if win(rev) else '未分出'])+' |')
print('\n[原始样本与分支](evidence/verify/conditional.jsonl) · [常规回归](round76.md) · [更宽的行](condwide.md)' if conditional else '\n[原始样本与分支](evidence/verify/frequency.jsonl) · [常规回归](round70.md) · [更宽的行](frequencywide.md)')
