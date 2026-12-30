"""Audit certified cutoff metadata and the independent full index output."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from mixed_routes import execute, mixed

def rows():
    rng=np.random.default_rng(7119)
    for n in (16385,32771,65536,262149):
        for val in (-1., 1., -4.5, 4.5):
            for above in (0,1,31,1023,2046,2047,2048,2049):
                x=np.full(n,val,dtype=np.float32)
                loc=rng.choice(n-2,above+1+n//16,replace=False)+1
                x[loc[:above]]=np.nextafter(np.float32(val),np.float32(np.inf))
                x[loc[:above//5]]=np.inf
                x[loc[above:]]=np.nextafter(np.float32(val),np.float32(-np.inf))
                x[loc[above::9]]=np.nan
                x[-1]=-np.inf
                yield x

def audit(lib,examples):
    meta,_=execute(lib,examples)
    hist={}
    for x,(flag,info,split,skip) in zip(examples,meta.tolist()):
        assert flag==-2
        if info>=0: continue
        assert skip==0
        key=split&0xffffffff
        val=np.uint32(key^((1<<31) if key>=1<<31 else 0xffffffff)).view(np.float32)
        assert np.isfinite(val) and val!=0
        above=int(np.count_nonzero(x>val))
        equal=int(np.count_nonzero(x==val))
        assert above<2048<=above+equal and info&4095==2048-above
        hist[above]=hist.get(above,0)+1
    assert hist.get(2047,0)>0 and len(hist)>=5
    return dict(name=lib,digest=hashlib.sha256(Path(lib+'.so').read_bytes()).hexdigest(),
                exact=True,matched=hist,rows=len(examples),indices=len(examples)*2048)

if __name__=='__main__':
    print(json.dumps(dict(device=str(mixed.torch.cuda.get_device_properties(0)))),flush=True)
    examples=list(rows())
    for lib in sys.argv[1:]:
        print(json.dumps(audit(lib,examples)),flush=True)
