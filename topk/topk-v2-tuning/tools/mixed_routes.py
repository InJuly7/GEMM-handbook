"""Replay ay3's cache gate on CPU using the actual selected metadata. No timing."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import numpy as np
import mixed
import residual

def replay(x,start,rec):
    flag,hint,split,skip=map(int,rec[:4])
    if flag!=-2: return 'no_repair'
    length=len(x)-skip
    if length==0: return 'direct'
    if skip and length<4096: return 'small'
    if not skip: return 'uncompressed'
    b,q=hint>>12,hint&4095
    if not (0x040<b<0x7c0 or 0x840<b<0xfbf): return 'special'
    if length+start%4>12288: return 'large'
    assert skip%4==0 and (split+start)%4==0 and 0<q<=2048
    v=np.concatenate([x[:split],x[split+skip:]])
    assert len(v)==length
    # Reconstruct the highest FP32 value rounded to this half-precision bucket.
    key=(b+1)*16
    bits=np.array([key-1,key],np.uint16)
    bits=~bits if b<0x800 else bits^np.uint16(0x8000)
    lo,hi=bits.view(np.float16).astype(np.float32)
    edge=np.float32(.5)*(lo+hi)
    if b>=0x800: edge=np.nextafter(edge,np.float32(-np.inf))
    mask=np.uint32(0xffffffff if b<0x800 else 0x80000000)
    delta=(edge.view(np.uint32)^mask)-(v.view(np.uint32)^mask)
    near=delta<2048
    samples=(np.arange(4)*2+1)[:,None]*(length//8)+np.arange(64)
    if int(near[samples].sum())*length<128*q: return 'declined'
    if near.sum()<q: return 'shortfall'
    assert np.count_nonzero(v>edge)==2048-q
    return 'resolved'

def execute(lib,examples):
    path=Path(lib+'.so')
    fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
    fn.argtypes=[mixed.audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
    fn.restype=ct.c_uint
    overflow=mixed.audit.overflow_rows(examples)
    fix=mixed.audit.fixture(examples,False,overflow)
    values,p,out,queue,expected,scores,groups=fix
    batch=len(examples)
    out.fill_(mixed.audit.SENTINEL)
    queue.fill_(mixed.audit.SENTINEL)
    queue[16]=0
    assert fn(p,batch,72,1)==72
    mixed.torch.cuda.synchronize()
    metadata=out.cpu().numpy()[16:-16].reshape(expected.shape)[:,:4].copy()
    assert set(np.where(metadata[:,0]==-2)[0])==groups['default']
    assert fn(p,batch,72,2)==72
    mixed.torch.cuda.synchronize()
    got=out.cpu().numpy()
    assert np.array_equal(got[16:-16].reshape(expected.shape),expected)
    queue=queue.cpu().numpy()
    for a in (queue,got):
        assert (a[:16]==mixed.audit.SENTINEL).all() and (a[-16:]==mixed.audit.SENTINEL).all()
    assert queue[16]==len(groups['default'])
    assert np.array_equal(values[0].cpu().numpy().view(np.uint32),scores.view(np.uint32))
    return metadata,values[2].cpu().numpy()

if __name__=='__main__':
    device=mixed.torch.cuda.get_device_properties(0)
    assert device.multi_processor_count==72
    print(json.dumps(dict(device=str(device),sha256={n:hashlib.sha256(Path(n+'.so').read_bytes()).hexdigest()
                      for n in ('aw1','ay3')})),flush=True)
    for count in (192,384,'control'):
        if count=='control':
            residual.setting=(8192,1023,'dense')
            cases=list(residual.inputs(192))
        else:
            cases=list(mixed.inputs(count))
        left,starts=execute('aw1',cases)
        right,_=execute('ay3',cases)
        assert np.array_equal(left,right)
        totals={}
        for x,start,row in zip(cases,starts,right):
            tag=replay(x,int(start),row)
            totals[tag]=totals.get(tag,0)+1
        print(json.dumps(dict(group=count,equal=True,rows=len(cases),routes=totals)),flush=True)
