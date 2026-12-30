"""Decode the first-stage result independently before GPU unpacking."""
import ctypes as ct
import hashlib,json,sys
import numpy as np
from pathlib import Path
from compact_cases import audit
from check_align import examples

dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
rows=list(examples())
# Exercise scan, exact capacity, and the compact queue with only marked rows.
print(json.dumps(dict(device=str(dev),rows=len(rows))),flush=True)
for size in (47,72,len(rows)):
    values,p,out,q,expect,scores,over=f=audit.fixture(rows[:size],False,audit.overflow_rows(rows[:size]))
    offsets=values[3].cpu().numpy().astype(np.int64)
    for n in sys.argv[1:]:
        path=Path(n+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        assert audit.check(path,fn,72,f)==size
        out.fill_(audit.SENTINEL)
        q.fill_(audit.SENTINEL)
        q[16]=0
        assert fn(p,size,72,1)==min(72,size)
        a=out[16:-16].cpu().numpy().reshape(size,2048)
        assert (a[:,0]==-2).all() and q[16].item()==size
        early=np.nonzero(a[:,1]&(1<<24))[0]
        pack=8 if n.startswith("ct") else (8,128,2048)[int(n[-1])%3]
        for i in early:
            split,skip=map(int,a[i,2:4])
            length=len(rows[i])-skip
            assert 4096<=length<=12288 and 0<=split<=length and skip>0
            logical=a[i,4:4+pack//2].view(np.uint16).astype(np.int64)
            assert (logical<length).all()
            decoded=np.where(logical<split,logical,logical+skip)+offsets[i]
            np.testing.assert_array_equal(decoded,expect[i,:pack])
            np.testing.assert_array_equal(a[i,pack:],expect[i,pack:])
        assert 0<len(early)<size
        assert fn(p,size,72,2)==min(72,size)
        np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(size,2048),expect)
        print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                             pack=pack,size=size,decoded=len(early),exact=True)),flush=True)
