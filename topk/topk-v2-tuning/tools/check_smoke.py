"""Validate the isolated quick.sh run. It is excluded from ranking and KDA tables."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import csv,sys
root=Path(__file__).resolve().parents[1]
name=sys.argv[1] if len(sys.argv)>1 else 'bh0'
assert name in ('bh0','bn4','bs3','cc3','ci0','cq1')
folder=root/'evidence'/('smoke' if name=='bh0' else 'smoke-'+name)
notes=(root/f'evidence/verify/quick-{name}.txt').read_text().splitlines()
assert [s for s in notes if s.startswith('C ') and s.endswith(' ok')]==['C q09 ok','C u3 ok',f'C {name} ok']
for n in ('q09','u3',name):
    src=(root/'src' if n!='q09' else root.parent/'topk-v2/trial')/(n+'.cu')
    source,lib,asm=[l.split()[0] for l in (folder/'quick'/(n+'.sha')).read_text().splitlines()]
    assert source==sha256(src.read_bytes()).hexdigest()
    path=folder/'stamps/C'/n
    assert path.with_suffix('.exit').read_text().strip()=='0'
    assert len(list(csv.DictReader(path.with_suffix('.csv').open())))==78
    assert path.with_suffix('.hash').read_text().splitlines()[1].split()[0]==lib
    assert '78 contexts collected' in path.with_suffix('.log').read_text()
    if n=='q09': continue
    for kind in ['standard','runs']+(['window','compact','plateaus','frontier','repeat'] if n==name else []):
        lines=(folder/'verify'/(kind+'.log')).read_text().splitlines()
        assert 'pci_bus_id=134,' in lines[0]
        assert any(s.startswith(n+'.so '+lib+' '+('100 calls 39321600 indices ok' if kind=='repeat' else 'ok ')) for s in lines),(kind,n)
print(f'quick.sh {name} passed standalone build, checks and three independent timestamp traces')
for m in ('CLDJH' if name in ('cc3','ci0','cq1') else 'CLJ'):
    values={}
    for order in ('forward','reverse'):
        for line in (folder/'quick'/f'{order}-{m}.log').read_text().splitlines():
            w=line.split()
            if w and w[0]=='time' and w[3]=='0':
                values.setdefault(Path(w[1]).stem,[]).append(float(w[4]))
    assert set(values)=={'q09','u3',name} and all(len(x)==10 for x in values.values())
    line=' '.join([m]+[f'{k} {median(v):.2f} us' for k,v in values.items()])
    assert line in notes
    print(line)
