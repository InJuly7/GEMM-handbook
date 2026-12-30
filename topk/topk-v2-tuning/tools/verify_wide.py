"""Audit adjacent-key cases and phase-one completion by window."""
from summarize import ev
import json
h,*rows=map(json.loads,(ev/'verify/wide-cases.jsonl').read_text().splitlines())
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
assert h['rows']==1134 and h['indices']==1134*2048
assert [r['lib'] for r in rows]==['cq1','cu0','cv4']+[f'cw{i}' for i in range(6)]
print('1134 rows per library with 378 cases near each of 2048, 4096 and 8192')
for r in rows:
    n=r['lib']
    assert r['digest'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert r['exact'] and len(r['by_boundary'])==3 and sum(r['by_boundary'])==r['solved']
    assert all(0<=k<=378 for k in r['by_boundary'])
    print(n,h['indices'],'exact indices, solved in selector:',*r['by_boundary'])
assert rows[0]['solved']==0
for a,b in [(3,5),(6,8)]:assert rows[a]['by_boundary']==rows[b]['by_boundary']
