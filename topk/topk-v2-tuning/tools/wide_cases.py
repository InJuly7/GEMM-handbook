"""Stress packed counters on both sides of each window with an independent stable sort."""
from pathlib import Path
import numpy as np
import json,hashlib,ctypes as ct,sys
from compact_cases import audit

def examples():
    rng=np.random.default_rng(950101)
    for half in (0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f):
        sign=-1 if half>=0x8000 else 1
        adjacent=np.array([half,half+sign],np.uint16).view(np.float16).astype(np.float32)
        edge=adjacent.mean(dtype=np.float32)
        if sign>0:edge=np.nextafter(edge,np.float32(-np.inf))
        base=int(edge.view(np.uint32))
        for size in (4096,8192,12276):
            for boundary in (2048,4096,8192):
                for high in (0,1,2046,2047,2048,size-1,size):
                    for delta in (-2,-1,0):
                        gap=np.full(32768,16384,dtype=np.int64)
                        gap[:size]=boundary+delta+1
                        gap[rng.permutation(size)[:high]]=boundary+delta
                        row=(base-sign*gap).astype(np.uint32).view(np.float32)
                        row[-1]=np.inf
                        yield row
dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
rows=list(examples())
assert len(rows)==1134
over=audit.overflow_rows(rows)
assert len(over['default'])==len(rows)
f=audit.fixture(rows,False,over)
values,p,out,q,expect,scores,_=f
print(json.dumps(dict(rows=len(rows),indices=expect.size,device=str(dev))),flush=True)
for n in sys.argv[1:]:
    path=Path(n+'.so')
    fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
    fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
    fn.restype=ct.c_uint
    assert audit.check(path,fn,72,f)==len(rows)
    out.fill_(audit.SENTINEL)
    q.fill_(audit.SENTINEL)
    q[16]=0
    assert fn(p,len(rows),72,1)==72
    first=out[16:-16].cpu().numpy().reshape(expect.shape)
    done=first[:,0]!=-2
    np.testing.assert_array_equal(first[done],expect[done])
    assert q[16].item()==len(rows)
    assert fn(p,len(rows),72,2)==72
    np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(expect.shape),expect)
    hits=done.reshape(6,3,3,7,3).sum(axis=(0,1,3,4))
    print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                         solved=int(done.sum()),by_boundary=hits.tolist(),exact=True)),flush=True)
