"""Cross-check sensitivity to the location of the hot scores inside a single coarse bin."""
from pathlib import Path
import ctypes as ct
import hashlib
import sys
import json
import numpy as np
import mixed

def inputs(count):
    # All examples overflow. Only the distance to the exact upper boundary varies.
    rng=np.random.default_rng(2687)
    for i in range(count):
        h=(0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f)[i%6]
        direction=-1 if h>=0x8000 else 1
        v=np.array([h,h+direction],np.uint16).view(np.float16).astype(np.float32)
        end=(v[0]+v[1])*np.float32(.5)
        if direction>0: end=np.nextafter(end,np.float32(-np.inf))
        bits=int(end.view(np.uint32))
        n=65536-i
        gap,width,step=setting
        d=rng.integers(gap,gap+width,size=n,dtype=np.int32)
        if step>1:
            d[np.arange(n)%step!=0]=gap+width-1
        x=(bits-direction*d.astype(np.int64)).astype(np.uint32).view(np.float32)
        x[-1]=np.inf
        yield x

if __name__=='__main__':
    device=mixed.torch.cuda.get_device_properties(0)
    assert 'pci_bus_id=134,' in str(device)
    mixed.inputs=inputs
    ops={}
    digests={}
    for path in map(Path,sys.argv[1:]):
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[mixed.audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        ops[path.stem]=fn
        digests[path.stem]=hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(dict(device=str(device),sha256=digests)),flush=True)
    for setting in [(0,3073,1),(1023,3073,1),(2048,3073,1),(8192,3073,1),
                    (1023,3073,16),(0,1024,16),(0,16384,1),(8192,32768,1)]:
        print(json.dumps(dict(setting=setting,**mixed.measure(ops,device,192,9))),flush=True)
