"""Distinguish proven progressions from rows with holes or late winners."""
import ctypes as ct
import hashlib,json,sys
import numpy as np
from pathlib import Path
from compact_cases import audit
def examples():
    for r in range(192):
        n=(24576,32768,65536)[r//64]+r%4
        x=np.full(n,-1.,np.float32)
        kind=(r//2)%8
        a,b=(0,n//2) if r%2 else (n//2,n)
        x[a:b]=1.
        if kind==1:x.fill(1.)
        if kind==2:x[a+2046]=-1.
        if kind==3:x[a+2047]=-1.
        if kind==4:x[b-1]=np.inf
        if kind==5:x[a+2049]=np.nextafter(np.float32(1),np.float32(2))
        if kind==6:x[a:a+3]=[np.nan,-np.inf,-0.]
        if kind==7:x[1:n:4]=1.
        yield x
dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
rows=list(examples())
names=sys.argv[1:]
assert names[0]=='cq1'
print(json.dumps(dict(rows=len(rows),device=str(dev))),flush=True)
for size,shift in [(47,0),(72,1),(73,2),(192,3),(192,0)]:
    group=rows[:size]
    over=audit.overflow_rows(group)
    assert len(over['default'])==size
    v,p,original,q,expect,scores,over=audit.fixture(group,False,over)
    raw=audit.torch.empty(original.numel()+3,dtype=original.dtype,device=original.device)
    out=raw.narrow(0,shift,original.numel())
    p.output=out[16:].data_ptr()
    for name in names:
        path=Path(name+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        raw.fill_(audit.SENTINEL)
        assert audit.check(path,fn,72,(v,p,out,q,expect,scores,over))==size
        out.fill_(audit.SENTINEL)
        q.fill_(audit.SENTINEL)
        q[16]=0
        assert fn(p,size,72,1)==min(72,size)
        first=out[16:-16].cpu().numpy().reshape(expect.shape)
        done=first[:,0]!=-2
        if name=='cq1':
            proven=first[:,3]==v[1].cpu().numpy()
            assert 0<proven.sum()<size and not done.any()
            assert np.all(np.diff(expect[proven],axis=1)==1)
        if name.startswith('cy'):assert done[proven].all()
        np.testing.assert_array_equal(first[done],expect[done])
        assert fn(p,size,72,2)==min(72,size)
        np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(expect.shape),expect)
        host=raw.cpu().numpy()
        assert np.all(host[:16+shift]==audit.SENTINEL) and np.all(host[16+shift+expect.size:]==audit.SENTINEL)
        print(json.dumps(dict(lib=name,digest=hashlib.sha256(path.read_bytes()).hexdigest(),exact=True,
             proven=int(proven.sum()),complete=int(done.sum()),size=size,shift=shift)),flush=True)
