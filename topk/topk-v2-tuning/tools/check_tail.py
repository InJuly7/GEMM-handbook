"""Regression for a last-element winner with unaligned starts at the list gate."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from mixed_routes import execute,mixed

def tests():
    for dtype in (np.float32(-1),np.float32(1)):
        for n in (262143,262144,262145,262146,262147):
            for _ in range(8):
                x=np.full(n,dtype,np.float32)
                x[-1]=np.inf
                yield x

if __name__=='__main__':
    examples=list(tests())
    print(json.dumps(dict(device=str(mixed.torch.cuda.get_device_properties(0)))),flush=True)
    for n in sys.argv[1:]:
        meta,starts=execute(n,examples)
        for x,s,(flag,info,pos,skip) in zip(examples,starts,meta.tolist()):
            assert flag==-2 and info>=0 and 0<skip<len(x)
            assert pos>=2048 and pos+skip<len(x)
            assert (int(s)+pos)%4==0 and skip%4==0
        print(json.dumps(dict(name=n,rows=len(examples),indices=len(examples)*2048,exact=True,
                              digest=hashlib.sha256(Path(n+'.so').read_bytes()).hexdigest(),
                              starts=sorted(set(map(int,starts))))),flush=True)
