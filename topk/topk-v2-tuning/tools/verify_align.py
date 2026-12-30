"""Check standard, shifted by one, two or three int32 positions."""
from pathlib import Path
import json,sys
ev=Path(__file__).resolve().parents[1]/'evidence'
batch=sys.argv[1]
libs={'r97':['cq1','cu0','cv4','cw4','cx3']+['cy'+str(i) for i in range(6)],
      'r96':['cq1','cu0','cv4','cw4','cw5']+['cx'+str(i) for i in range(6)],
      'r95':['ci0','cq1','cu0','cv1','cv4']+['cw'+str(i) for i in range(6)],
      'r94':['ci0','cq1','cu0','cr2','cs3']+['cv'+str(i) for i in range(6)],
      'r93':['ci0','cq1','cn3','ct1','ct2']+['cu'+str(i) for i in range(6)],
      'r92':['ci0','ck5','cq1','cn0','cn3']+['ct'+str(i) for i in range(6)],
      'r91':['ck5','cq1','cm0','cr2']+['cs'+str(i) for i in range(6)],
      'r90':['ci0','ck5','cm0']+['cr'+str(i) for i in range(6)],
      'r89':['bs3','ci0','ck5']+['cq'+str(i) for i in range(7)],
      'r88':['bs3','ci0','ck3','ck5']+['cp'+str(i) for i in range(7)],
      'r86':['bs3','cc3','ci0']+['cn'+str(i) for i in range(6)],
      'r85':['bs3','cc3','ci0']+['cm'+str(i) for i in range(6)],
      'r84':['bs3','cc3','ci0']+['cl'+str(i) for i in range(6)],
      'r83':['bs3','cc3','ci0']+['ck'+str(i) for i in range(6)],
      'r81':['bs3','bv0','ca5','cc1','cc3']+['ci'+str(i) for i in range(6)],
      'r80':['bs3','bz2']+['ch'+str(i) for i in range(7)],
      'r79':['bs3','ca5','bz2','bz4','cf0']+['cg'+str(i) for i in range(7)],
      'r78':['bs3','bz2']+['cf'+str(i) for i in range(7)],
      'r77':['bs3','bv0','bv4']+['ce'+str(i) for i in range(6)],
      'r73':['bs3','bv0','bv1']+['ca'+str(i) for i in range(6)],
      'r68':['bn4','bs3']+['bv'+str(i) for i in range(7)],
      'r72':['bs3','bu1']+['bz'+str(i) for i in range(7)]}[batch]
h,*rows=map(json.loads,(ev/'verify'/f'align-{batch}.jsonl').read_text().splitlines())
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
assert h['indices']==h['rows']*2048==544*2048 and [r['lib'] for r in rows]==libs
for r in rows:
    n=r['lib']
    assert r['sha256'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert r['exact'] and r['residues']==[0,4,8,12] and r['counts']==[544]*4
    print(n,4*h['indices'],'indices verified over 4 output alignments')
if batch=='r68':
    base=ev.parent
    assert (base/'src/bv4.cu').read_bytes().splitlines()[3:]==(base.parent/'topk-v2-select/staging/src/g01.cu').read_bytes().splitlines()[3:]
    print('bv4 device code and test body match card 6 g01')
