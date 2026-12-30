"""Validate the complete per-row route counts against pinned device runs."""
import json,sys
from pathlib import Path
from itertools import product
ev=Path(__file__).resolve().parents[1]/'evidence'
extra='r66' in sys.argv
names=['bq4']+[f'bt{i}' for i in range(6)] if extra else ['bi2','bm1','bq1','bq4','bq5']
file='routes-r66.jsonl' if extra else 'sparse-routes.jsonl'
head,*rows=map(json.loads,(ev/'verify'/file).read_text().splitlines())
assert 'pci_bus_id=134,' in head['device'] and 'gfx938' in head['device']
assert list(head['sha256'])==names
for n,h in head['sha256'].items():
    assert {h}=={p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
cases=[(1024,0),(1024,1),(1024,513),(512,0),(256,0)]
assert [(r['spacing'],r['phase'],r['lib']) for r in rows]==[(*c,n) for c,n in product(cases,names)]
print('# 稀疏长行的逐行分支核验\n')
print('每组 144 行，分数主体为 −1。相位是第一个扰动点的位置。选择后保存标记，再执行修复，逐一比对 294912 个输出索引、输入位模式、队列和哨兵。表中的列表行单独计数，已知阈值列只统计没有列表的行。\n')
print('| 间距 | 相位 | 版本 | 列表 | 已知阈值 | 压缩 | 通用 | 其余路径的行号 |')
print('|---:|---:|---|---:|---:|---:|---:|---|')
columns=['list','known','compressed','generic']
for r in rows:
    h=r['counts']
    assert r['exact'] and r['indices']==294912
    assert set(h)<=set(columns) and min(h.values())>0 and sum(h.values())==144
    missed=r['missed']
    assert sorted(set(missed))==missed and all(0<=i<144 for i in missed)
    assert len(missed)==h.get('compressed',0)+h.get('generic',0)
    s='、'.join(map(str,missed[:4]))+('…' if len(missed)>4 else '') if missed else '无'
    vals=[r['spacing'],r['phase'],r['lib']]+[h.get(k,0) for k in columns]+[s]
    print('| '+' | '.join(map(str,vals))+' |')
print(f'\n[逐组核验记录](evidence/verify/{file}) · [生成与校验](tools/sparse_routes.py) · [未平移的双序计时]({"pairwide" if extra else "gatedwide"}.md)')
