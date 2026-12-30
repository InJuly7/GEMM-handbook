"""Check that a saturated cutoff accepts exactly the rows proven by full ranks."""
from summarize import ev
import json
h,*rows=map(json.loads,(ev/'verify/slide-cases.jsonl').read_text().splitlines())
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
assert h['rows']==768 and h['indices']==768*2048
assert [r['lib'] for r in rows]==['cq1','cw4','cw5']+[f'cx{i}' for i in range(6)]
print('768 rows per library. The 256 probe entries intentionally miss every high score.')
for r in rows:
    n=r['lib']
    assert r['digest'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert r['exact'] and r['solved']==sum(v for group in r['hits'] for part in group for v in part)
    if n.startswith('cx'):
        shift=3072 if n in ('cx2','cx5') else 4096
        for b,tie_key in enumerate((3072,4096)):
            for i,high in enumerate((0,2046,2047,2048)):
                for j,ties in enumerate((0,1,2047,2048)):
                    # The final infinity is always above the normal bucket.
                    # If even the tied scores precede bin zero, its endpoint
                    # is valid only if exactly K winners have been found.
                    valid=high+ties==2047 if tie_key<shift else high<=2047<=high+ties
                    assert r['hits'][b][i][j]==24*valid,(n,b,i,j,r['hits'][b][i][j],valid)
    print(n,h['indices'],'exact indices and',r['solved'],'early completions')
