"""Exercise both store alignments without narrowing the standard oracle."""
import ctypes as ct
import hashlib,json,sys
from pathlib import Path
import numpy as np
from compact_cases import audit,cases
import residual

def examples():
    for a in cases():
        if len(a)>4097:
            yield a
    for shape in [(8192,1023,'dense'),(8192,2048,'dense'),(12276,0,'ties'),(8192,0,'decoy')]:
        residual.setting=shape
        yield from residual.inputs(32)

if __name__=='__main__':
    rows=list(examples())
    torch=audit.torch
    dev=torch.cuda.get_device_properties(0)
    over=audit.overflow_rows(rows)
    values,p,out,q,expected,scores,groups=audit.fixture(rows,False,over)
    print(json.dumps(dict(device=str(dev),rows=len(rows),indices=expected.size)),flush=True)
    raw=torch.empty(out.numel()+3,dtype=out.dtype,device=out.device)
    for n in sys.argv[1:]:
        path=Path(n+'.so')
        fn=ct.CDLL(str(path.resolve()),mode=ct.RTLD_LOCAL).launch
        fn.argtypes=[audit.Params,ct.c_uint,ct.c_uint,ct.c_int]
        fn.restype=ct.c_uint
        counts=[]
        residues=[]
        for start in range(4):
            raw.fill_(audit.SENTINEL)
            y=raw.narrow(0,start,out.numel())
            p.output=y[16:].data_ptr()
            residues.append(p.output%16)
            counts.append(audit.check(path,fn,dev.multi_processor_count,(values,p,y,q,expected,scores,groups)))
            host=raw.cpu().numpy()
            assert np.all(host[:start+16]==audit.SENTINEL) and np.all(host[start+16+expected.size:]==audit.SENTINEL)
        assert residues==[0,4,8,12]
        print(json.dumps(dict(lib=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),residues=residues,counts=list(map(int,counts)),exact=True)),flush=True)
