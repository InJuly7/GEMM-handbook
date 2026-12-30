"""Check prefix, suffix, interior, ambiguous keys, holes, higher outliers and padding."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'acceptance'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def cases():
    for n in (16381,16405,32769,65536,131071):
        for peak in (np.float32(1.),np.float32(-1.),np.float32(-0.),np.float32(np.inf),np.float32(-np.inf)):
            floor=np.nan if peak==-np.inf else -np.inf
            for i,j in ((0,n//2),(n//2,n),(n//4,3*n//4),(n//2,n//2+2049)):
                for defect in range(7):
                    x=np.full(n,floor,np.float32)
                    x[i:j]=peak
                    if defect==1: x[i+17]=floor
                    if defect==2: x[j-1]=np.nextafter(peak,np.float32(np.inf))
                    if defect==3: x[(j+97)%n]=peak
                    if defect==4: x[i:j:2]=np.nextafter(peak,np.float32(-np.inf))
                    if defect==5: x[(i-7)%n]=np.inf
                    if defect==6: x[i+13:j:41]=np.nan
                    yield x

if __name__=='__main__':
    paths=[Path(s) for s in sys.argv[1:]]
    audit.rows=cases
    audit.main(paths)
