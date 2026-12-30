"""Alternating signs, tail list sizes, ineligible rows and input padding."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from mixed_routes import execute,mixed

def cases():
    rng=np.random.default_rng(599091)
    for value in (1.,-1.,2.25,-2.25):
        for strict in (0,1,2,3,31,32,33,63,64,65,254,255,256,257,504,511,512,513,1023,1024,1025,2047):
            n=262144+int(rng.integers(1,4096))
            x=np.full(n,value,np.float32)
            loc=rng.choice(n-4096,strict+55,replace=False)+4096
            x[loc[:strict]]=np.nextafter(np.float32(value),np.float32(np.inf))
            x[loc[:strict:7]]=np.inf
            x[loc[strict:]]=np.nan
            x[8:80:4]=-np.inf
            x[20:32:2]=np.nextafter(np.float32(value),np.float32(np.inf))
            # Without nearby lower outliers, very small lists are already
            # handled by run compression. Put a hole on each side of the
            # anchor while leaving all strict winner counts unchanged.
            for i in (3*(n//8)-257,3*(n//8)+257):
                while x[i]!=value: i+=1
                x[i]=-np.inf
            yield x

if __name__=='__main__':
    print(json.dumps(dict(device=str(mixed.torch.cuda.get_device_properties(0)))),flush=True)
    rows=list(cases())
    for lib in sys.argv[1:]:
        meta,_=execute(lib,rows)
        sizes=[]
        for x,(flag,info,split,tail) in zip(rows,meta.tolist()):
            assert flag==-2
            if not (info&0x20000000): continue
            assert info<0 and 0<=tail<=1024
            key=split&0xffffffff
            v=np.uint32(key^(0x80000000 if key>=1<<31 else 0xffffffff)).view(np.float32)
            assert np.isfinite(v) and v!=0
            assert np.count_nonzero(x[4096:]>v)==tail
            assert np.count_nonzero(x!=v)<=2048
            assert info&4095==2048-np.count_nonzero(x>v)
            sizes.append(tail)
        assert {0,1,31,32,63,64,65,511,512,513,1023,1024}<=set(sizes),sizes
        print(json.dumps(dict(name=lib,digest=hashlib.sha256(Path(lib+'.so').read_bytes()).hexdigest(),
                              rows=len(rows),indices=len(rows)*2048,exact=True,sizes=sizes)),flush=True)
