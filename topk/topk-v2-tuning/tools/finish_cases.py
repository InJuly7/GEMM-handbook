"""Check full selector output as well as enqueued-but-unfinished rows."""
from pathlib import Path
import ctypes as ct
import json,hashlib,sys
import numpy as np
from compact_cases import audit
from check_align import examples

dev=audit.torch.cuda.get_device_properties(0)
assert 'pci_bus_id=134,' in str(dev) and dev.multi_processor_count==72
rows=list(examples())
print(json.dumps(dict(device=str(dev),rows=len(rows))),flush=True)
for size in (47,72,73,len(rows)):
    group=rows[:size]
    values,p,out,q,expect,scores,over=f=audit.fixture(group,False,audit.overflow_rows(group))
    cap=min(size,72)
    for n in sys.argv[1:]:
        path=Path(n+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        assert audit.check(path,fn,72,f)==size
        out.fill_(audit.SENTINEL)
        q.fill_(audit.SENTINEL)
        q[16]=0
        assert fn(p,size,72,1)==cap
        a=out[16:-16].cpu().numpy().reshape(size,2048)
        saved=q.cpu().numpy()
        assert saved[16]==size and len(set(saved[17:17+cap])&set(range(size)))==cap
        assert np.all(saved[:16]==audit.SENTINEL) and np.all(saved[17+cap:]==audit.SENTINEL)
        early=np.nonzero(a[:,0]!=-2)[0]
        assert 0<len(early)<size
        np.testing.assert_array_equal(a[early],expect[early])
        # A completed row in either list must not be reprocessed. Its scores
        # may change after the selector without affecting these exact results.
        idx=audit.torch.as_tensor(early,device=out.device)
        previous=values[0][idx].clone()
        values[0][idx]=0.
        assert fn(p,size,72,2)==cap
        np.testing.assert_array_equal(out[16:-16].cpu().numpy().reshape(size,2048),expect)
        np.testing.assert_array_equal(q.cpu().numpy(),saved)
        values[0][idx]=previous
        assert audit.check(path,fn,72,f)==size
        print(json.dumps(dict(lib=n,digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                             cap=cap,size=size,complete=len(early),exact=True)),flush=True)
