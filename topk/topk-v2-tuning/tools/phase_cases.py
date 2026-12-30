"""Move existing winners in row zero while preserving the exact score multiset."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from sparse_routes import make,run,torch,width,k

def examples():
    data=make(1024,0)
    row=data[0][0,:width]
    src=row.copy()
    pivot=width//8
    major=3*pivot
    # Each of the four sampled octets starts with one periodic winner.
    # Use additional winners from outside the octets to disable more pairs.
    donors=[i for i in range(major+1024,major+32*1024,1024) if src[i]>-1.]
    for case in ('base','local','double','octet','all'):
        row[:]=src
        if case in ('local','double'):
            row[major],row[major+1]=row[major+1],row[major]
            if case=='double':
                i=donors[0]
                assert i==major+1024
                row[i],row[major+2]=row[major+2],row[i]
        if case in ('octet','all'):
            positions=[i*pivot+j for i in ([3] if case=='octet' else [1,3,5,7]) for j in range(0,8,2)]
            for i,j in zip(donors,positions):
                if row[j]==-1.:
                    row[i],row[j]=row[j],row[i]
        assert np.array_equal(np.sort(src),np.sort(row))
        data[4][0]=np.sort(np.argsort(-row,kind='stable')[:k])
        assert data[5][0]==np.count_nonzero(row[4096:]>-1.)
        yield case,data

def test(names):
    print(json.dumps(dict(device=str(torch.cuda.get_device_properties(0)),
        sha256={n:hashlib.sha256(Path(n+'.so').read_bytes()).hexdigest() for n in names})),flush=True)
    for case,data in examples():
        for n in names:
            result=run(data,n)
            print(json.dumps(dict(case=case,**result)),flush=True)
if __name__=='__main__':
    test(sys.argv[1:])
