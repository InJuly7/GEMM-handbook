"""Extra CPU oracle cases for clipped runs. Keep original acceptance checks."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'acceptance'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def cases():
    rng=np.random.default_rng(19229)
    for r in range(192):
        n=[16385,16386,20483,32767,32768,32769,65537,131077][r%8]
        width=[2047,2048,2049,2051,2052,2055,2056,4096,n//2,n-3][(r//8)%10]
        start=int(rng.integers(max(0,n//2-width+1),min(n-width,n//2)+1))
        x=np.full(n,-1.,dtype=np.float32)
        x+=rng.integers(0,3073,n,dtype=np.int32)*2.0**-24
        ref=[np.inf,-np.inf,np.nan,-0.,0.,-1.,-1.+2048*2**-24,1.][(r%8+r//8)%8]
        x[start:start+width]=ref
        x[-1]=np.inf
        if r%3==0:
            x[n//2+1]=0.75
        if r%5==0:
            x[-2047:]=2.
        yield x
    # Mixed coarse/special values with a winner on either side of a long run.
    for n in [81921,131072,131073,262145,819199]:
        for ref in [1.,-1.,-0.,np.nan]:
            x=np.full(n,ref,np.float32)
            x[::max(1,n//7)]=np.inf
            x[n//8:n//8+2048]=rng.standard_normal(2048)
            yield x

if __name__=='__main__':
    original=list(cases())
    paths=[Path(s) for s in sys.argv[1:]]
    for batch in (original[:192],[np.zeros(4097,np.float32)]+original[192:]):
        audit.rows=lambda:iter(batch)
        audit.main(paths)
