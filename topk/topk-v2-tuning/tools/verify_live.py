"""Bind the vector, word and wave tail sweep to the tested builds."""
import json
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
header,*rows=map(json.loads,(ev/'verify/live-cases.jsonl').read_text().splitlines())
assert 'pci_bus_id=134,' in header['device'] and 'gfx938' in header['device']
extents=sorted({z+d for z in [4108,5120,7168,8192,9216,11264,12288] for d in range(-7,10)})
assert header['extents']==extents and header['rows']==8*len(extents)==952
assert [r['lib'] for r in rows]==['bs3','ci0','ck3','ck5']+[f'cp{i}' for i in range(7)]
for row in rows:
    n=row['lib']
    assert row['digest'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert row['exact'] and row['indices']==952*2048
    print(n,952,'rows',row['indices'],'indices, 119 compressed extents, 8 starts verified')
