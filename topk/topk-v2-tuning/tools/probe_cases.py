"""Adversarial peak probes and K-1/K/K+1 higher keys for fused selectors."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'acceptance'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def rows():
    yield np.zeros(4097,np.float32)
    rng=np.random.default_rng(260511)
    for n in [32765,32768,32771,65539,131070]:
        for half in (0xbc00,0x3c0f):
            direction=-1 if half>=0x8000 else 1
            pair=np.array([half,half+direction],np.uint16).view(np.float16).astype(np.float32)
            edge=(pair[0]+pair[1])*np.float32(.5)
            if direction>0: edge=np.nextafter(edge,np.float32(-np.inf))
            for above in (0,1,2046,2047,2048,2049,2055):
                for pattern in range(4):
                    d=rng.integers(2046,8192,n,dtype=np.int32)
                    # Poison the center, all stripes or just their complement.
                    probes=np.arange(n//2-16,n//2+272)
                    stripes=np.concatenate([np.arange(i*(n//8)-16,i*(n//8)+80) for i in [1,3,5,7]])
                    if pattern==0: d[probes]=rng.integers(0,2046,len(probes))
                    if pattern==1: d[stripes]=rng.integers(0,2046,len(stripes))
                    if pattern==2:
                        d[:]=rng.integers(0,2046,n)
                        d[probes]=d[stripes]=2046
                    if pattern==3:
                        d[:]=2045
                        d[stripes]=rng.integers(0,2046,len(stripes))
                        d[probes]=rng.integers(0,2046,len(probes))
                    row=(int(edge.view(np.uint32))-direction*d.astype(np.int64)).astype(np.uint32).view(np.float32)
                    row[1:4]=[np.nan,-np.inf,-0. if direction==1 else -np.inf]
                    if above: row[-above:]=np.inf
                    yield row

if __name__=='__main__':
    audit.rows=rows
    audit.main([Path(s) for s in sys.argv[1:]])
