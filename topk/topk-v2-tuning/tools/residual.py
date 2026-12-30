"""Vary the useful prefix while preserving the long central plateau and exact endpoint."""
from pathlib import Path
import ctypes as ct
import hashlib
import json
import sys

import numpy as np
import mixed

def inputs(count):
    rng=np.random.default_rng(65039)
    width,gap,kind=setting
    for r in range(count):
        n=65536-r
        half=(0xbc00,0xc010,0xadb0,0x3c0f,0x440f,0x250f)[r%6]
        direction=-1 if half>=0x8000 else 1
        pair=np.array([half,half+direction],np.uint16).view(np.float16).astype(np.float32)
        edge=(pair[0]+pair[1])*np.float32(.5)
        if direction>0: edge=np.nextafter(edge,np.float32(-np.inf))
        base=int(edge.view(np.uint32))
        row=np.full(n,np.uint32(base-direction*8192),np.uint32)
        d=rng.integers(gap,gap+3073,width,dtype=np.int32)
        if kind=='ties':
            d[np.arange(width)%16!=0]=gap+1023
        elif kind=='decoy':
            # Only the four regions around the probe positions are near.
            d[:]+=4096
            for j in range(4):
                start=(2*j+1)*(width//8)
                d[start-32:start+96]=rng.integers(0,2048,128)
        row[:width]=(base-direction*d.astype(np.int64)).astype(np.uint32)
        x=row.view(np.float32)
        x[-1]=np.inf
        yield x

if __name__=='__main__':
    device=mixed.torch.cuda.get_device_properties(0)
    assert device.multi_processor_count==72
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
    for setting in [(4096,0,'dense'),(6144,1023,'dense'),(8192,1023,'dense'),
                    (8192,1536,'dense'),(8192,2048,'dense'),(8192,4096,'dense'),
                    (8192,0,'ties'),(8192,0,'decoy'),(10240,1023,'dense'),
                    (12276,1023,'dense'),(12288,1023,'dense'),(16384,1023,'dense')]:
        print(json.dumps(dict(setting=setting,**mixed.measure(ops,device,192,11))),flush=True)
