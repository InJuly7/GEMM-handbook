"""Verify every full float4 load for all permitted compressed lengths and offsets."""
import numpy as np
for groups in (4,8,16,64):
    lanes=64//groups
    lane=np.arange(64,dtype=np.int64)[None,:]
    checked=0
    for pad in range(4):
        size=np.arange(4096,12289-pad,dtype=np.int64)[:,None]
        pivot=(2*(lane//lanes)+1)*(size//(2*groups))
        i=((pivot+pad)&~3)-pad+4*(lane%lanes)
        assert (i>=0).all() and (i+4<=size).all()
        assert not ((i+pad)%4).any()
        # All possible splits are aligned at i+pad divisible by four.
        # Consequently a float4 cannot straddle the removed interval.
        assert np.min(np.diff(i,axis=1))>=4
        checked+=i.size
    print(groups,'groups,',checked,'full aligned float4 loads inside retained scores')
