"""Verify the proposal through exact upper, intervening and tie counts."""
import ctypes as ct
from pathlib import Path
import hashlib,json,sys
import numpy as np
from compact_cases import audit

def rows():
    # The terminal infinity consumes one slot. The other 2047 must come
    # from either near keys, unsampled middle keys, the proposal or below.
    for h in (0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f):
        sign=-1 if h>=0x8000 else 1
        v=np.array([h,h+sign],np.uint16).view(np.float16).astype(np.float32)
        top=np.mean(v,dtype=np.float32)
        if sign==1:top=np.nextafter(top,np.float32(-np.inf))
        base=int(top.view(np.uint32))
        for hot in (2048,2049,4094,4095,6143,8191):
            for above,extra,ties in ((2047,0,1024),(2046,0,1024),(1024,1022,2048),
                    (1024,1023,2048),(1024,1024,2048),(0,0,2046),(0,0,2047),(0,0,2048),
                    (1024,512,510),(1024,512,511),(1024,512,512),(0,2047,2047)):
                # All possible aligned probes land inside the proposed set.
                # Keep tie support away from the deleted plateau.
                points=np.concatenate([np.arange(i-8,i+80) for i in (1024,3072,5120,7168)])
                other=np.setdiff1d(np.arange(8192),points)
                d=np.full(32768,16384,np.int64)
                d[:8192]=hot+512
                d[points]=hot
                d[other[:ties-len(points)]]=hot
                start=ties-len(points)
                d[other[start:start+above]]=np.arange(above)%2048
                d[other[start+above:start+above+extra]]=hot-1
                assert np.count_nonzero(d==hot)==ties
                x=(base-sign*d).astype(np.uint32).view(np.float32)
                x[-1]=np.inf
                yield x

def main(names):
    dev=audit.torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count==72 and 'pci_bus_id=134,' in str(dev)
    data=list(rows())
    overflow=audit.overflow_rows(data)
    assert len(overflow['default'])==len(data)==432
    f=audit.fixture(data,False,overflow)
    print(json.dumps(dict(rows=len(data),indices=f[4].size,device=str(dev))),flush=True)
    for n in names:
        path=Path(n+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        assert audit.check(path,fn,72,f)==len(data)
        vals,p,out,q,_,_,_=f
        out.fill_(audit.SENTINEL)
        q.zero_()
        assert fn(p,len(data),72,1)==72
        h=out[16:-16].cpu().numpy().reshape(len(data),2048)
        done=h[:,0]!=-2
        np.testing.assert_array_equal(h[done],f[4][done])
        todo=h[~done]
        assert np.all((todo[:,1]&4095)==2047)
        assert np.all((32768-todo[:,3]>=8192)&(32768-todo[:,3]<=8200))
        assert fn(p,len(data),72,2)==72
        np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(len(data),2048),f[4])
        print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                             solved=int(done.sum()),exact=True)),flush=True)
if __name__=='__main__':main(sys.argv[1:])
