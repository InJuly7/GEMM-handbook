"""Force probe underestimation and test the saturated endpoint with and without a valid tie."""
import ctypes as ct
import numpy as np
from pathlib import Path
from compact_cases import audit
import hashlib,json,sys

def examples():
    rng=np.random.default_rng(9603)
    for half in (0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f):
        sign=-1 if half>=0x8000 else 1
        edge=np.array([half,half+sign],np.uint16).view(np.float16).astype(np.float32).mean(dtype=np.float32)
        if sign>0:edge=np.nextafter(edge,np.float32(-np.inf))
        base=int(edge.view(np.uint32))
        for origin in (3072,4096):
            for high in (0,2046,2047,2048):
                for ties in (0,1,2047,2048):
                    for pad in range(4):
                        n=32768
                        split=((8192+pad+3)&~3)-pad
                        length=split+n+pad-((n+pad-1)&~3)
                        avail=np.ones(8192,bool)
                        for groups in (8,16,64):
                            lanes=64//groups
                            for j in range(groups):
                                first=(((2*j+1)*(length//(2*groups))+pad)&~3)-pad
                                assert 0<=first and first+4*lanes<=8192
                                avail[first:first+4*lanes]=False
                        pos=rng.permutation(np.flatnonzero(avail))
                        assert len(pos)>high+ties
                        gap=np.full(n,16384,np.int64)
                        gap[:8192]=10240+np.arange(8192)%509
                        gap[pos[:high]]=np.arange(high)%2048
                        gap[pos[high:high+ties]]=origin
                        row=(base-sign*gap).astype(np.uint32).view(np.float32)
                        row[-1]=np.inf
                        yield row

dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
rows=list(examples())
over=audit.overflow_rows(rows)
assert len(over['default'])==len(rows)==768
values,p,out,q,expect,scores,_=f=audit.fixture(rows,False,over)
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
    assert fn(p,len(rows),72,2)==72
    np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(expect.shape),expect)
    hits=done.reshape(6,2,4,4,4).sum(axis=(0,4))
    print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                         solved=int(done.sum()),hits=hits.tolist(),exact=True)),flush=True)
