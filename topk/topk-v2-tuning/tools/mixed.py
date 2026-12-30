"""Mixed length/score batches. Run after sourcing DTK, with HIP_VISIBLE_DEVICES set."""
import ctypes as ct
import os
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'acceptance'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'topk-v2/acceptance'))
import check_outputs as audit

def inputs(count):
    rng=np.random.default_rng(236021)
    order=rng.permutation(384)
    for r,rank in enumerate(order):
        limit=(8192,16384,32768,65536,131072)[r%5]
        n=int(rng.integers(limit//2+1,limit+1))
        x=rng.standard_normal(n,dtype=np.float32)
        if rank < count:
            if rank%4==0:
                x.fill(-1.)
                x[int(n*0.8)]=np.inf
            elif rank%4==1:
                x[:]=-1.+np.random.default_rng(31000+r).integers(0,3073,n)*2.**-24
            elif rank%4==2:
                x.fill(-0.)
                x[::257]=2.
            else:
                x[n//3:]=1.
                x[:n//3]*=np.float32(0.01)
        elif rank%3==0:
            x.fill(-1.)
            x[::max(1,n//audit.K)][:audit.K]=1.
        yield x

def measure(ops,device,count,rounds):
    examples=list(inputs(count))
    overflow=audit.overflow_rows(examples)
    assert len(overflow['default'])==count
    fix=audit.fixture(examples,False,overflow)
    p=fix[1]
    for name,fn in ops.items():
        assert audit.check(Path(name),fn,device.multi_processor_count,fix)==count
    torch.cuda.synchronize()
    stream=torch.cuda.default_stream()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples={k:[[[],[]],[[],[]]] for k in ops}
    for order,keys in enumerate((list(ops),list(reversed(ops)))):
        for key in keys:
            for _ in range(5): ops[key](p,len(examples),device.multi_processor_count,0)
        torch.cuda.synchronize()
        for t in range(rounds):
            for arm in range(2):
                for key in keys:
                    fn=ops[key]
                    a.record(stream)
                    for _ in range(3): fn(p,len(examples),device.multi_processor_count,0)
                    b.record(stream)
                    b.synchronize()
                    samples[key][order][(arm+t)%2].append(a.elapsed_time(b)*1000/3)
    for name,fn in ops.items():
        assert audit.check(Path(name),fn,device.multi_processor_count,fix)==count
    return dict(rows=len(examples),elements=sum(map(len,examples)),maxlen=max(map(len,examples)),
                overflow=count,checked=True,samples_us=samples)

if __name__=='__main__':
    device=torch.cuda.get_device_properties(0)
    ops={}
    sha={}
    for path in map(Path,sys.argv[1:]):
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        ops[path.stem]=fn
        sha[path.stem]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert device.multi_processor_count==72 and "pci_bus_id=134," in str(device)
    print(json.dumps(dict(device=str(device),sha256=sha,torch=torch.__version__,numpy=np.__version__)),flush=True)
    for count in [0,36,72,73,192,384]:
        print(json.dumps(measure(ops,device,count,int(os.getenv("MIXED_ROUNDS","11")))),flush=True)
