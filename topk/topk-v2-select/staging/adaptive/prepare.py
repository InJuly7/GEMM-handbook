"""Derive the phase checks and timing loop from round 44."""

from pathlib import Path

s = (
    Path("refine/mixed.py")
    .read_text()
    .replace('"g09", "g10", "g11"', '"g12", "g13", "g14"')
)
a = s.index('    for mode in ("mixed",):')
b = s.index("            assert check.overflow_rows", a)
s = (
    s[:a]
    + """    for mode in ("single","mix","holdout"):
        cases=[1024,1536,1792,2046,2047,2176,2304,2560,3072]
        mixtures=[(1024,3072),(1536,2047),(2046,2047),(1024,1536,1792,2046,2047,2176,2304,2560,3072)]
        for k in (cases if mode=="single" else range(len(mixtures))):
            sizes=[k] if mode=="single" else mixtures[k]
            population=np.resize(np.array(sizes),N)
            seed=20261230
            if mode=="holdout":
                seed=937215
                np.random.default_rng(seed).shuffle(population)
            x=np.stack([make(mode,int(v),seed+r) for r,v in enumerate(population)])
"""
    + s[b:]
)
a = s.index("            def predict(")
b = s.index("            for o in range(2)", a)
s = (
    s[:a]
    + """            def count(center,width):
                base=(center+pad[:,None])//4*4-pad[:,None]
                ix=base[:,:,None]+np.arange(width)
                assert ix.min()>=0 and ix.max()<8192
                return (x[np.arange(N)[:,None,None],ix]>np.float32(-1+2**-13)).sum(axis=(1,2))

            base=(2*np.arange(16)+1)*8196//32
            estimate=count(base,16)*8196
            ambiguous=(estimate>=128*2047)&(estimate<256*2047)
            def expanded(score):
                return (estimate>=256*2047)|(ambiguous&(score*8196>=832*2047))
            wide=count(base,64)
            sparse=count((8*np.arange(16)[:,None]+np.array([1,3,4,7])).ravel()*8196//128,16)
            masks=[count((2*np.arange(4)+1)*(8196//8),64)*8196>=128*2047,
                    estimate>=128*2047,estimate>=256*2047,estimate>=160*2047,
                    expanded(wide),expanded(sparse)]
            usable=population>=2047
            print("checked",mode,k,usable.sum(),ambiguous.sum(),N*2048,
                  *(f"{(mask&~usable).sum()}/{(~mask&usable).sum()}" for mask in masks),flush=True)
"""
    + s[b:]
)
Path("adaptive/mixed.py").write_text(s)
