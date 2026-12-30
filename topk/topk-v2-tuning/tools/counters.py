"""Bind each HCU dispatch to the benchmark's validated, ordered launch list."""
import csv
from scratch import scratch
from pathlib import Path
import re
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parents[1]/'mqa-logits/tools'))
from diagnostics import counters

def read(folder, kind, mode):
    direct = kind.startswith("pmc")
    path = folder / (kind+'-'+mode if direct else kind)
    hot=mode in ("a","b","e","f","l","m")
    expected = 432 if hot else 850 if mode == 'C' else 144 if mode=='L' else 856 if mode in 'IXDJ' else 0
    log = (path/'run.log').read_text()
    assert not re.search(r'terminated by signal|segmentation fault|\[error\]|failed to load|corrupted|traceback|error:',log,re.I),path
    batch=432 if hot else 144 if mode=='L' else 856
    assert f'mode {mode} rows {batch}' in log and (not direct or 'HIP_PROF:finish' in log)
    names = re.findall(rf'^ok \./([\w]+)\.so {expected} {batch*2048} ',log,re.M)
    rows = list(csv.DictReader((path/('metrics.csv' if direct else 'out.csv')).open()))
    assert len(rows) == 2*len(names) > 0, (folder,kind,names,len(rows))
    result = {}
    for i,r in enumerate(rows):
        stage = ("ragged","repair")[i%2]
        assert 'topk_'+stage+'_kernel' in r['KernelName'] and int(r['Index'])==i
        assert (int(r['grd']),int(r['wgr']),int(r['scr'])) == (batch*1024,1024,scratch(names[i//2],stage))
        key = names[i//2], stage
        if direct:
            assert r['gpu-id']=='4'
            result[key] = counters(r,kind)
        else:
            assert int(r['SQ_WAVES']) == batch*16
            result[key] = {k:int(v) for k,v in r.items() if k.startswith('SQ_')}
    return result

def summarize(folder,mode='C'):
    base = read(folder,'pmc',mode)
    kinds=['pmc-read','pmc-write']
    if (folder/'waits').is_dir(): kinds+=['waits','math']
    for kind in kinds:
        data = read(folder,kind,mode)
        assert list(data) == list(base)
        for key, values in data.items():
            for metric,value in values.items():
                if metric not in base[key]:
                    base[key][metric]=value
                elif kind in ['waits','math']:
                    assert value==base[key][metric],(key,metric,base[key][metric],value)
    for (name,stage),v in base.items():
        yield dict(batch=folder.name,mode=mode,version=name,stage=stage,**v)

rows = [r for folder in sorted((root/'evidence').glob('p[0-9]*')) if folder.is_dir() for r in summarize(folder)]
for controls in sorted((root/'evidence').glob('count*')):
    if not controls.is_dir(): continue
    for mode in 'ORF':
        rows.extend(summarize(controls,mode))
peaks=root/'evidence/peaks'
if peaks.exists():
    for mode in 'IXD':
        rows.extend(summarize(peaks,mode))
for folder in ('scalar','finalmetrics'):
    path=root/'evidence'/folder
    if path.exists():
        for mode in 'CDJ':
            rows.extend(summarize(path,mode))
for path in (root/'evidence/longmetrics',root/'evidence/gatemetrics'):
    if path.exists():
        for mode in 'LJ':
            rows.extend(summarize(path,mode))
path=root/"evidence/shortmetrics"
if path.exists():
    for mode in "AO":
        rows.extend(summarize(path,mode))
path=root/"evidence/spillmetrics"
if path.exists():
    for mode in "FJ":
        rows.extend(summarize(path,mode))
for path in (root/'evidence/longout',root/'evidence/ldsout',root/'evidence/dppout'):
    if path.exists():
        for mode in 'DJ':
            rows.extend(summarize(path,mode))
path=root/'evidence/hot/metrics'
if path.exists():
    for mode in 'ef':
        rows.extend(summarize(path,mode))
path=root/"evidence/outside/metrics-out"
if path.exists():
    for mode in "ef":
        rows.extend(dict(row,mode="o"+mode) for row in summarize(path,mode))
path=root/"evidence/direct/metrics-direct"
if path.exists():
    for mode in "ef":
        rows.extend(dict(row,mode="d"+mode) for row in summarize(path,mode))
for path in (root/"evidence/speculate",root/"evidence/sharedrank"):
    if path.exists():
        for mode in "DJC":
            rows.extend(summarize(path,mode))
path=root/"evidence/headers"
if path.exists():
    for mode in "PW":rows.extend(summarize(path,mode))
path=root/"evidence/scorefloor/metrics-scorefloor"
if path.exists():
    for mode in "eflm":rows.extend(dict(row,mode="s"+mode) for row in summarize(path,mode))
path=root/"evidence/cachedrank/metrics-cachedrank"
if path.exists():
    for mode in "eflm":rows.extend(dict(row,mode="k"+mode) for row in summarize(path,mode))
path=root/"evidence/fusedrank/metrics-fusedrank"
if path.exists():
    for mode in "eflm":rows.extend(dict(row,mode="v"+mode) for row in summarize(path,mode))
path=root/"evidence/progression"
if path.exists():rows.extend(summarize(path,"I"))
path=root/"evidence/cachedrank/metrics-mixedrank"
if path.exists():
    for mode in "ab":rows.extend(dict(row,mode="k"+mode) for row in summarize(path,mode))
writer = csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(rows)
