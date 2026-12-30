"""Reuse all buffers without resetting any output or queue bytes between launches."""
from pathlib import Path
import ctypes as ct
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'acceptance'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def build(count):
    rng=np.random.default_rng(count+147)
    examples=[]
    for r,rank in enumerate(rng.permutation(192)):
        n=(4097,8189,8192,8193,16378,16384,16385,32767,32768,32769,65536)[r%11]
        if r==191: n=65537
        if rank<count:
            x=np.full(n,(-np.inf,np.nan,-0.,-1.,2.,0.00000001)[r%6],np.float32)
            x[::211]=np.inf
            if r%6==3: x+=rng.integers(0,3073,n)*np.float32(2**-24)
        else:
            if r<8: n=(0,1,2047,2048,2049,2050,4095,4096)[r]
            x=rng.standard_normal(n,dtype=np.float32)
            if r%3==1 and n>2048:
                x.fill(-1)
                x[:2048]=1
        examples.append(x)
    overflow=audit.overflow_rows(examples)
    assert len(overflow["default"])==count
    return audit.fixture(examples,False,overflow)

def check(path,fixtures):
    fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
    fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
    fn.restype=ct.c_uint
    values,p,out,queue=fixtures[0][:4]
    # Use separate destination allocations so fixture zero stays immutable.
    buffers=[torch.empty_like(v) for v in values]
    for field,buf in zip(("scores","lengths","starts","offsets"),buffers):
        setattr(p,field,buf.data_ptr())
    out.fill_(audit.SENTINEL)
    queue.fill_(audit.SENTINEL)
    for t in range(100):
        count=(0,72,192,73,0,192,72,73,192,0)[t%10]
        src,ref_params,_,_,expected,_,groups=fixtures[count]
        assert ref_params.stride==p.stride
        for origin,target in zip(src,buffers): target.copy_(origin)
        cap=fn(p,192,72,0)
        torch.cuda.synchronize()
        got=out.cpu().numpy()
        q=queue.cpu().numpy()
        assert cap==72 and q[16]==count
        used=min(count,cap)
        valid=set(q[17:17+used])
        assert len(valid)==used and valid<=groups["default"]
        for arr in (got,q):
            assert (arr[:16]==audit.SENTINEL).all() and (arr[-16:]==audit.SENTINEL).all()
        assert np.array_equal(got[16:-16],expected.ravel()),(path,t)
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),100,'calls',192*2048*100,'indices ok',flush=True)

if __name__=='__main__':
    print(torch.cuda.get_device_properties(0),flush=True)
    fixtures={n:build(n) for n in (0,72,73,192)}
    for name in sys.argv[1:]:
        check(Path(name),fixtures)
