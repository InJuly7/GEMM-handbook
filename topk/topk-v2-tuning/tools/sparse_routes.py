"""Inspect every row with the original 144-row stride, offsets and starts."""
from pathlib import Path
from collections import Counter
import ctypes as ct
import hashlib,sys,json
import numpy as np
import mixed

torch=mixed.torch
rows,width,k=144,524288,2048

def make(spacing,phase):
    stride=width+4
    scores=np.full((rows,stride),np.inf,np.float32)
    starts=np.arange(rows,dtype=np.int32)%4
    offsets=np.arange(rows,dtype=np.int32)*7
    lengths=width-np.arange(rows,dtype=np.int32)
    expected=np.empty((rows,k),np.int32)
    winners=[]
    for r,n in enumerate(lengths):
        x=scores[r,starts[r]:starts[r]+n]
        x.fill(-1.)
        ix=np.arange(phase,int(n),spacing,dtype=np.uint32)
        u=ix*np.uint32(2654435761)+np.uint32(r*37)
        x[ix]=np.float32(-1.)+(u%3073).astype(np.float32)*np.float32(2.**-24)
        x[-1]=np.inf
        expected[r]=np.sort(np.argsort(-x,kind='stable')[:k])+offsets[r]
        winners.append(int(np.count_nonzero(x[4096:]>-1.)))
    return scores,starts,offsets,lengths,expected,winners

def run(data,n):
    scores,starts,offsets,lengths,expected,winners=data
    lib=Path(n+'.so')
    fn=ct.CDLL(str(lib.resolve()),mode=ct.RTLD_LOCAL).launch
    fn.argtypes=[mixed.audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
    fn.restype=ct.c_uint
    values=[torch.from_numpy(a).cuda() for a in (scores,lengths,starts,offsets)]
    guard=mixed.audit.SENTINEL
    out=torch.full((rows*k+32,),guard,dtype=torch.int32,device='cuda')
    q=torch.full((rows+33,),guard,dtype=torch.int32,device='cuda')
    q[16]=0
    p=mixed.audit.Params(*(a.data_ptr() for a in values),out[16:].data_ptr(),width+4,k,width+4,q[16:].data_ptr(),0)
    assert fn(p,rows,72,1)==72
    torch.cuda.synchronize()
    meta=out.cpu().numpy()[16:-16].reshape(rows,k)[:,:4].copy()
    assert fn(p,rows,72,2)==72
    torch.cuda.synchronize()
    result=out.cpu().numpy()
    queue=q.cpu().numpy()
    assert np.array_equal(expected,result[16:-16].reshape(expected.shape))
    assert np.array_equal(values[0].cpu().numpy().view(np.uint32),scores.view(np.uint32))
    for a in (result,queue):
        assert np.all(a[:16]==guard) and np.all(a[-16:]==guard)
    assert queue[16]==rows and len(set(queue[17:89]))==72 and np.all(queue[89:-16]==guard)
    counts=Counter()
    missed=[]
    for r,(flag,hint,split,skip) in enumerate(meta.tolist()):
        assert flag==-2
        if hint&0x20000000:
            assert hint<0 and skip==winners[r] and skip<=1024
            counts['list']+=1
        elif hint<0:
            counts['known']+=1
        else:
            counts['compressed' if skip else 'generic']+=1
            missed.append(r)
    return dict(lib=n,counts=counts,missed=missed,indices=rows*k,exact=True)

if __name__=='__main__':
    names=sys.argv[1:]
    print(json.dumps(dict(device=str(torch.cuda.get_device_properties(0)),
        sha256={n:hashlib.sha256(Path(n+'.so').read_bytes()).hexdigest() for n in names})),flush=True)
    for spacing,phase in [(1024,0),(1024,1),(1024,513),(512,0),(256,0)]:
        data=make(spacing,phase)
        for n in names:
            print(json.dumps(dict(spacing=spacing,phase=phase,**run(data,n))),flush=True)
        del data
