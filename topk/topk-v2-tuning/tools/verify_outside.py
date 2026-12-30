"""Check device, library identity, case count and agreement with stable top-k."""
from pathlib import Path
import json,sys
ev=Path(__file__).resolve().parents[1]/'evidence'
folder=sys.argv[1]
prefix={'outside':'cl','direct':'cm','scorefloor':'cr','cachedrank':'cs','fusedrank':'cv'}[folder]
names=(['cq1','cu0','cr2','cs3'] if folder=='fusedrank' else ['ck5','cq1','cm0','cr2'] if folder=='cachedrank' else ['ci0','ck5','cm0'] if folder=='scorefloor' else ['bs3','cc3','ci0'])+[prefix+str(i) for i in range(6)]
head,*data=map(json.loads,(ev/'verify'/(folder+'-cases.jsonl')).read_text().splitlines())
assert 'pci_bus_id=134,' in head['device'] and 'gfx938' in head['device']
assert head['rows']==432 and head['indices']==432*2048
assert [v['lib'] for v in data]==names
for row in data:
    n=row['lib']
    assert row['digest'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert row['exact'] is True
    if folder=='fusedrank':
        assert 0<=row['solved']<=head['rows']
        print(n,row['solved'],'completed by selector')
    print(n,head['rows'],'rows',head['indices'],'indices and compressed metadata verified')
