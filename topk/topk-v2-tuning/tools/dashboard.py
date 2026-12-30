"""Build the offline timing and KDA explorer. Only verified CSV files are embedded."""
from pathlib import Path
import csv,json
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
def records(name):
    with (root/'evidence'/name).open() as f:
        yield from csv.DictReader(f)
paths=defaultdict(list)
for r in records('paths.csv'):
    paths[r['mode']].append([r['version'],float(r['select_us']),float(r['repair_us']),float(r['repair_pct']),float(r['span_us'])])
from summarize import samples
raw={}
timing=defaultdict(dict)
for r in records('timing.csv'):
    key=r['batch'],r['mode']
    if key not in raw:
        raw[key]=samples(root/'evidence'/key[0],key[1])
    rec=raw[key][r['version']]['values']
    assert round(rec[2],4)==float(r['median_us'])
    timing[r['batch']].setdefault(r['mode'],[]).append([r['version']]+[rec[2],rec[0],rec[1],rec[5]])
for folder,tag in [("hot",""),("outside","o"),("direct","d"),("scorefloor","s"),("cachedrank","k"),("fusedrank","v")]:
    path=root/"evidence"/folder/"results"
    if not path.exists():continue
    for m in "abeflm":
        body=samples(path,m)
        timing[folder][tag+m]=[[n]+[v["values"][i] for i in (2,0,1,5)] for n,v in body.items()]
pmc=defaultdict(lambda:defaultdict(dict))
fields='SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR read_bytes_model write_bytes_model SQ_INSTS_VALU SQ_INSTS_LDS SQ_LDS_BANK_CONFLICT SQ_WAIT_CNT_VM SQ_WAIT_BARRIER'.split()
fields_meta=['vgpr_count','sgpr_count','sgpr_spill_count','vgpr_spill_count','private_segment_fixed_size','group_segment_fixed_size']
meta={(r['library'],r['stage']):[int(r[k]) for k in fields_meta] for r in records('verify/resources.csv')}
for r in records('counters.csv'):
    group=r['batch']+' · '+r['mode']
    stage=pmc[group][r['stage']]
    assert r['version'] not in stage
    stage[r['version']]=[int(r[k]) if r[k] else None for k in fields]+meta.get((r['version'],r['stage']),[None]*len(fields_meta))
pmc={k:v for k,v in pmc.items() if len(v['repair'])>=2}
assert all(set(g['repair'])==set(g['ragged']) for g in pmc.values())
doc=(root/'tools/dashboard.html').read_text()
for tag,table in [('PMC',pmc),('PATHS',paths),('TIMES',timing),('SCALING',json.loads((root/'evidence/gridscan/summary.json').read_text()))]:
    doc=doc.replace('/*'+tag+'*/',json.dumps(table,separators=(',',':')).replace('<','\\u003c'))
print(doc)
