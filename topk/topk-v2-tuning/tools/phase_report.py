"""Verify the targeted adversarial moves in the 512K sweep."""
from pathlib import Path
import json
ev=Path(__file__).resolve().parents[1]/'evidence'
h,*rows=map(json.loads,(ev/'verify/phase.jsonl').read_text().splitlines())
names=['bq4','bt0','bt1','bt2','bt5']
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device'] and list(h['sha256'])==names
for n,v in h['sha256'].items():
    assert v in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
print('# 固定分值集合，改变扰动位置\n')
print('在第 0 行互换现有分数。每组核对排序后的完整分值集合，更新稳定排序的索引对照。其余 143 行完全相同。表格是实际进入列表的行数。每项对照 294912 个输出。\n')
print('| 输入 | 操作 | '+' | '.join(names)+' |')
print('|---|---|'+'---:|'*len(names))
data=iter(rows)
for case,label in [('base','不移动'),('local','把第 8 号样本的高分移到第 9 号'),('double','再把一个高分移到第 10 号'),
                   ('octet','打断第 8 至 15 号样本的全部四对'),('all','打断 32 个样本的全部 16 对')]:
    counts=[]
    for n in names:
        r=next(data)
        assert r['case']==case and r['lib']==n and r['indices']==294912 and r['exact']
        assert r['missed'] in ([],[0])
        assert r['counts']==({'list':144} if not r['missed'] else {'list':143,'generic':1})
        counts.append(str(r['counts']['list']))
    print('| '+' | '.join([case,label]+counts)+' |')
assert next(data,None) is None
print('\n[第 0 行的变换](tools/phase_cases.py) · [逐行分支摘要](evidence/verify/phase.jsonl) · [6 号卡独立计时](../topk-v2-select/sparse/phase/README.md)')
