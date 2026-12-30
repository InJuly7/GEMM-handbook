"""Recheck paired and bit-frequency-based sampling on identical score multisets."""
import ctypes as ct
from pathlib import Path
import json,sys,hashlib
import numpy as np
import mixed
from phase_cases import examples,run,torch,width,k

def measure(data,names,rounds):
    scores,starts,offsets,lengths,expected,winners=data
    rows=len(lengths)
    records={n:run(data,n) for n in names}
    values=[torch.from_numpy(a).cuda() for a in (scores,lengths,starts,offsets)]
    out=torch.empty(rows*k+32,dtype=torch.int32,device='cuda')
    q=torch.empty(rows+33,dtype=torch.int32,device='cuda')
    p=mixed.audit.Params(*(v.data_ptr() for v in values),out[16:].data_ptr(),width+4,k,width+4,q[16:].data_ptr(),0)
    ops={}
    for n in names:
        fn=ct.CDLL(str(Path(n+'.so').resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[mixed.audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        ops[n]=fn
    guard=mixed.audit.SENTINEL
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples={n:[[[],[]] for _ in range(2)] for n in names}
    for o,group in enumerate([names,names[::-1]]):
        for n in group:
            for _ in range(5):ops[n](p,rows,72,0)
        torch.cuda.synchronize()
        for t in range(rounds):
            for arm in range(2):
                for i in range(len(group)):
                    j=len(group)-1-i if (t//len(group))%2 else i
                    s=(j+1)//2 if j%2 else len(group)-j//2
                    n=group[(s+t)%len(group)]
                    a.record()
                    for _ in range(3):ops[n](p,rows,72,0)
                    b.record()
                    b.synchronize()
                    samples[n][o][(arm+t)%2].append(a.elapsed_time(b)*1000/3)
    for n in names:
        out.fill_(guard)
        q.fill_(guard)
        assert ops[n](p,rows,72,0)==72
        torch.cuda.synchronize()
        x,y=out.cpu().numpy(),q.cpu().numpy()
        assert np.array_equal(x[16:-16].reshape(expected.shape),expected)
        assert y[16]==rows and len(set(y[17:89]))==72 and all(y[89:-16]==guard)
        for v in (x,y):assert all(v[:16]==guard) and all(v[-16:]==guard)
    assert np.array_equal(values[0].cpu().numpy().view(np.uint32),scores.view(np.uint32))
    return dict(records=records,samples=samples,checked=True)

if __name__=='__main__':
    names=sys.argv[1:]
    assert len(names)==6
    print(json.dumps(dict(device=str(torch.cuda.get_device_properties(0)),sha256={
        n:hashlib.sha256(Path(n+'.so').read_bytes()).hexdigest() for n in names})),flush=True)
    for case,data in examples():
        print(json.dumps(dict(case=case,**measure(data,names,24))),flush=True)
