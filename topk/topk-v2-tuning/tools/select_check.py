"""Compare the complete selection function emitted in two compiler outputs."""
import gzip,hashlib
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def region(name):
    text=gzip.decompress((ev/'selector'/(name+'.s.gz')).read_bytes())
    assert hashlib.sha256(text).hexdigest()==(ev/'r60'/(name+'.sha')).read_text().splitlines()[2].split()[0]
    symbol=b'_ZN6sglang18topk_ragged_kernel'
    a=text.index(symbol,text.index(b'.section\t.text.'+symbol))
    b=text.index(b'.Lfunc_end1:',a)
    assert text[b:].splitlines()[1].startswith(b'\t.size\t'+symbol)
    return text[a:b]
s=region('bn1')
assert s==region('bn4')
print('bn1 bn4 same ragged assembly region',len(s),'bytes',hashlib.sha256(s).hexdigest())
for m in 'FMSQPW':
    for order in ('forward','reverse'):
        lines=(ev/'assembly'/f'{order}-{m}.log').read_text().splitlines()
        for name in ('bn1','bn4'):
            row,=[s.split() for s in lines if s.startswith('ok ./'+name+'.so ')]
            assert row[2:4]==['0','1753088']
    print(m,'no overflows for either library in either order')
