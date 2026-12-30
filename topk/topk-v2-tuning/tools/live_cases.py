"""Cover the final byte, partial word, partial wave, and complete cache boundary."""
import hashlib,json,sys,ctypes as ct
from pathlib import Path
import numpy as np
from compact_cases import audit
def examples(extents):
    rng=np.random.default_rng(880)
    for extent in extents:
        for start in range(8):
            rem=start%4
            prefix=(extent-1)&~3
            n=49152+extent-prefix-rem
            lead=prefix-rem
            row=np.full(n,-1.,np.float32)
            # An exact plateau is removed between [prefix,49152) in the
            # aligned representation. All final vector widths occur.
            row[:lead]=np.float32(-1)+rng.integers(2100,4096,lead,dtype=np.int32)*2.**-24
            row[-1]=np.inf
            if start>=4:row[lead-6:lead]=np.float32(-1)+4096*2.**-24
            yield row
extents=sorted({z+d for z in [4108,5120,7168,8192,9216,11264,12288] for d in range(-7,10)})
data=list(examples(extents))
dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
values,p,out,q,expected,scores,groups=f=audit.fixture(data,False,audit.overflow_rows(data))
sizes=values[1].cpu().numpy()
starts=values[2].cpu().numpy()
print(json.dumps(dict(rows=len(data),device=str(dev),extents=extents)),flush=True)
for n in sys.argv[1:]:
    path=Path(n+'.so')
    fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
    fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
    fn.restype=ct.c_uint
    assert audit.check(path,fn,72,f)==len(data)
    q.zero_()
    assert fn(p,len(data),72,1)==72
    h=out[16:-16].cpu().numpy().reshape(len(data),2048)
    assert (h[:,0]==-2).all() and (h[:,3]>0).all()
    measured=sizes-h[:,3]+starts%4
    np.testing.assert_array_equal(measured,np.repeat(extents,8))
    assert fn(p,len(data),72,2)==72
    np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(len(data),2048),expected)
    print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),indices=expected.size,exact=True)),flush=True)
