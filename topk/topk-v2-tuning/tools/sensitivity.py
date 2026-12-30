"""Measure sensitivity to rare overlapping hardware timestamps on one stream."""
import csv
from pathlib import Path
from statistics import median
import sys
from critical import ev,analyze

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('mode version pairs overlapping max_overlap_ns span_us filtered_us delta_us'.split())
for p in sorted(f for d in ['stamps','hot/stamps','outside/stamps','direct/stamps','scorefloor/stamps','cachedrank/stamps','fusedrank/stamps'] for f in (ev/d).glob('*/*.csv')):
    v,n,span,*_=analyze(p)
    with p.open() as f:
        ops=list(csv.DictReader(f))[12:-18]
    delta=[]
    spans=[]
    for a,b in zip(ops[::2],ops[1::2]):
        overlap=int(a['EndNs'])-int(b['BeginNs'])
        if overlap>0: delta.append(overlap)
        else: spans.append(int(b['EndNs'])-int(a['BeginNs']))
    assert len(spans)+len(delta)==n==24 and spans
    filtered=round(median(spans)/1000,3)
    out.writerow([{'outside':'o','direct':'d','scorefloor':'s','cachedrank':'k','fusedrank':'v'}.get(p.parents[2].name,'')+p.parent.name,v,n,len(delta),max(delta,default=0),span,filtered,round(filtered-span,3)])
