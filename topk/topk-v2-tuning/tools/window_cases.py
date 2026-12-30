"""Stress exact upper intervals on both sides of zero and around the Kth item."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'acceptance'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def cases():
    yield np.zeros(8192,np.float32)
    rng=np.random.default_rng(298713)
    for h in (0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f):
        direction=-1 if h>=0x8000 else 1
        v=np.array([h,h+direction],np.uint16).view(np.float16).astype(np.float32)
        end=(v[0]+v[1])*np.float32(.5)
        if direction>0: end=np.nextafter(end,np.float32(-np.inf))
        bits=int(end.view(np.uint32))
        for width in (1024,2048,3072):
            for delta in (-1,0,1,97):
                for excess in (0,17,1023):
                    n=int(rng.integers(32768,98304))
                    need=2048-excess
                    count=need+delta
                    d=rng.integers(width,width+2048,size=n,dtype=np.int32)
                    d[:count]=rng.integers(0,width,size=count)
                    d[0]=0
                    d[1:count:2]=width-1
                    d[count:count+8]=width
                    x=(bits-direction*d.astype(np.int64)).astype(np.uint32).view(np.float32)
                    x[count+8:count+8+excess]=np.inf
                    x[-3:]=[np.nan,-np.inf,np.nan]
                    rng.shuffle(x)
                    yield x

if __name__=='__main__':
    audit.rows=cases
    audit.main([Path(s) for s in sys.argv[1:]])
