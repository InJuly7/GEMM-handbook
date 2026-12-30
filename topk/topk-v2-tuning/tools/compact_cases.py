"""Exact rank, head/tail and alignment checks for a compressed finite bucket."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'acceptance'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def cases():
    yield np.zeros(4097,np.float32)
    rng=np.random.default_rng(311225)
    for half in (0xbc00,0xc010,0x3c0f,0x440f):
        direction=-1 if half>=0x8000 else 1
        pair=np.array([half,half+direction],np.uint16).view(np.float16).astype(np.float32)
        edge=(pair[0]+pair[1])*np.float32(.5)
        if direction>0: edge=np.nextafter(edge,np.float32(-np.inf))
        def score(d):
            return np.asarray(int(edge.view(np.uint32))-direction*np.asarray(d,np.int64),np.uint32).view(np.float32)
        for width in (4089,4096,4103,8188,8191,8192,8195,12276,12280,12286,12288,12292,16384):
            for extra in (-1,0,1,311):
                for above in (1,203):
                    n=49152+int(rng.integers(0,4))
                    row=np.full(n,score(6144),np.float32)
                    d=rng.integers(2048,4096,width,dtype=np.int32)
                    count=2048-above+extra
                    d[:count]=rng.integers(0,2048,count,dtype=np.int32)
                    d[:count:2]=2047
                    d[0]=0
                    rng.shuffle(d)
                    row[:width]=score(d)
                    # Keep the suffix short for both values of above.
                    row[:above-1]=np.inf
                    if above>1:
                        # Relocate overwritten scores just before the plateau.
                        row[width:width+above-1]=score(d[:above-1])
                    row[-1]=np.inf
                    if extra==311:
                        row[-2]=score(0)
                        row[-4:-2]=[np.nan,-np.inf]
                    yield row

if __name__=='__main__':
    audit.rows=cases
    audit.main([Path(s) for s in sys.argv[1:]])
