"""Prove marker slot lifetime and exact upper-edge coverage at rank 2048."""
import ctypes as ct
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'acceptance'))
import check_outputs as audit

def examples():
    for half in (0xbc00,0x3c0f):
        direction=-1 if half>=0x8000 else 1
        pair=np.array([half,half+direction],np.uint16).view(np.float16).astype(np.float32)
        edge=(pair[0]+pair[1])*np.float32(.5)
        if direction>0:edge=np.nextafter(edge,np.float32(-np.inf))
        for delta in (0,1,2,2045,2046,2047,2048):
            for i in range(8):
                # At the sampler, 64/256 score at distance 0, 1, ..., 63.
                # The other values are outside the window. Remaining winners
                # are spread far from the middle. Keep at least 17 cutoff ties.
                d=np.full(65536,4095,np.int32)
                d[32768:32832]=np.arange(64)
                above=min(delta,64)
                n=2048-above-9
                d[8:8+n]=0
                d[-17:]=delta
                x=(int(edge.view(np.uint32))-direction*d.astype(np.int64)).astype(np.uint32).view(np.float32)
                rank=np.partition(-x,2047)[2047]
                assert -rank==x[-1]
                yield x,delta

def main(names):
    dev=torch.cuda.get_device_properties(0)
    assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
    rows,deltas=zip(*examples())
    f=audit.fixture(rows,False,{'default':set(range(len(rows)))})
    vals,p,out,q,ref,_,_=f
    print(json.dumps(dict(device=str(dev),rows=len(rows),indices=ref.size)),flush=True)
    for name in names:
        path=Path(name+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        audit.check(path,fn,72,f)
        limit=2046 if name in ('bw2','cb0','cb4') else 2048
        hits={}
        for rep in range(3):
            q.zero_()
            out.fill_(audit.SENTINEL)
            assert fn(p,len(rows),72,1)==72
            h=out[16:-16].cpu().numpy().reshape(ref.shape)[:,:4]
            for r,(x,d) in enumerate(zip(rows,deltas)):
                assert h[r,0]==-2 and (h[r,1]<0)==(d<limit),(name,r,d,h[r])
                if d<limit:
                    v=x[-1].view(np.uint32).item()
                    key=v^(0xffffffff if v&0x80000000 else 0x80000000)
                    assert int(h[r,2])&0xffffffff==key and h[r,1]&4095==2048-int((x>x[-1]).sum())
                    assert h[r,3]==0
                elif h[r,2]!=0 or h[r,3]!=0:
                    raise AssertionError((r,d,h[r]))
                if not rep:hits[d]=hits.get(d,0)+int(h[r,1]<0)
        print(json.dumps(dict(name=name,digest=hashlib.sha256(path.read_bytes()).hexdigest(),hits=hits,exact=True,repeats=3)),flush=True)
if __name__=='__main__':
    main(sys.argv[1:])
