"""Generate an independent coverage diagnostic without changing the event loop."""

from pathlib import Path

s = Path("../../cross/tools/probe_edge.py").read_text()
a = s.index("    high =")
b = s.index("    return x", a)
s = (
    s[:a]
    + """    top = np.float32(-1 + 2**-12)
    step = np.float32(2**-24)
    if mode == "start":
        ix=np.arange(k)
    elif mode == "end":
        ix=np.arange(8192-k,8192)
    else:
        ix=np.random.default_rng(73591).permutation(8192)[:k]
    depth=(np.arange(k)*37)%2048 if mode!="second" else np.ones(k)
    x[ix]=top-step*depth.astype(np.float32)
    assert (x[:8192]>top-step*2048).sum()==k
"""
    + s[b:]
)
s = (
    s.replace(
        '"bn1", "f01", "f02", "f03", "bn4"', '"bs3", "g03", "g04", "g05", "g06", "g07"'
    )
    .replace('"old", "new", "both", "neither"', '"start", "end", "random", "second"')
    .replace("(2046, 3072)", "(2046, 2047, 3072)")
)
a = s.index("            mid =")
b = s.index("            for o in range(2)", a)
s = (
    s[:a]
    + """            def predict(groups):
                center=(2*np.arange(groups)+1)*8196//(2*groups)
                if groups==4:
                    center=(2*np.arange(4)+1)*(8196//8)
                base=(center+pad[:,None])//4*4-pad[:,None]
                ix=base[:,:,None]+np.arange(256//groups)
                assert ix.min()>=0 and ix.max()<8192
                hits=(x[ix]>np.float32(-1+2**-13)).sum(axis=(1,2))
                return int((hits*8196>=128*2047).sum())
            print("checked",mode,k,predict(4),predict(64),predict(16),N*2048,flush=True)
"""
    + s[b:]
)
s = s.replace(
    "Place the last probe hit on either side of the aligned sampling window.",
    "Measure fixed populations at several locations and two key distributions.",
)
Path("distribution.py").write_text(s)
