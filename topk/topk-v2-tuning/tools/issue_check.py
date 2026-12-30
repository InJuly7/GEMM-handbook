"""Compare the complete selection function emitted in two compiler outputs."""
import gzip,hashlib,sys
live=sys.argv[1:]==["live"]
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def region(name):
    text=gzip.decompress((ev/'selector'/(name+'.s.gz')).read_bytes())
    assert hashlib.sha256(text).hexdigest()==(ev/{'bs3':'r65','cc3':'r75','ci0':'r81','ci2':'r81','ck5':'r83','cp1':'r88','cp5':'r88'}[name]/(name+'.sha')).read_text().splitlines()[2].split()[0]
    symbol=b'_ZN6sglang18topk_ragged_kernel'
    a=text.index(symbol,text.index(b'.section\t.text.'+symbol))
    b=text.index(b'.Lfunc_end1:',a)
    assert text[b:].splitlines()[1].startswith(b'\t.size\t'+symbol)
    return text[a:b]
versions=('ci0','ck5','cp1','cp5') if live else ('bs3','cc3','ci0','ci2')
s=region(versions[0])
for name in versions:
    assert region(name)==s,name
print(*versions,'same ragged assembly region',len(s),'bytes',hashlib.sha256(s).hexdigest())
for m in 'FMSQPW':
    for order in ('forward','reverse'):
        lines=(ev/('livetest' if live else 'general')/f'{order}-{m}.log').read_text().splitlines()
        for name in versions:
            row,=[s.split() for s in lines if s.startswith('ok ./'+name+'.so ')]
            assert row[2:4]==['0','1753088']
    print(m,'no overflows for any of the four libraries in either order')
