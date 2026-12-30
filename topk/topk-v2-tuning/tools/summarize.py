"""Validate every sample and keep timing groups separate. No pooling across orders for gates."""
from collections import defaultdict
import csv, json, os, sys
from digests import verify
from pathlib import Path
from statistics import median, quantiles

root = Path(__file__).resolve().parents[1]
ev = root/'evidence'
src = {p.stem:p for p in (root/'src').glob('*.cu')}
src['q09']=root.parent/'topk-v2/trial/q09.cu'
src['r22']=root.parent/'topk-v2/restore/r22.cu'
for p in (root.parent/'topk-v2-select/src').glob('s*.cu'):
    src[p.stem]=p
src['b32']=root.parent/'topk-v2-select/cross/src/b32.cu'
def readlog(f):
    records={}
    for line in f.read_text().splitlines():
        fields=line.split()
        if not fields: continue
        kind=fields[0]
        if kind=='device':
            assert fields[1]=='BW1102' and 'gfx938' in fields[2] and fields[4]=='72' and fields[6]=='64'
            mode=fields[8]
            assert mode==f.stem[-1]
            n=int(fields[10])
        elif kind in ('ok','stage','time'):
            name=Path(fields[1]).stem
            if kind=='ok':
                assert int(fields[3])==n*2048
                assert name not in records
                records[name]=[{}, {}, {}, {}]
                continue
            t=int(fields[2])
            group=records[name]
            if kind=='time':
                tag=int(fields[3])
                assert tag in (0,1) and t not in group[tag]
                group[tag][t]=float(fields[4])
            else:
                assert t not in group[2]
                for i in (2,3):
                    group[i][t]=float(fields[i+1])
    assert records
    return records

def samples(folder,mode):
    f,r=[readlog(folder/f'{order}-{mode}.log') for order in ['forward','reverse']]
    assert list(f)==list(reversed(r))
    assert list(f)==list(readlog(folder/'B.log'))
    result={}
    for name in f:
        groups=[f[name],r[name]]
        assert all(set(g[0])==set(g[1])==set(range(len(f[name][0]))) for g in groups)
        assert len(f[name][0])>=3
        assert all(len(g[2])==len(g[3])==9 for g in groups) or all(not g[2] for g in groups)
        a,b=[[list(g[i].values()) for g in groups] for i in (0,1)]
        noise=max(abs(median(y)/median(x)-1) for x,y in zip(a,b))
        stage=[median(list(f[name][i].values())+list(r[name][i].values())) if f[name][i] else '' for i in (2,3)]
        q=quantiles(sum(a,[]),n=10,method='inclusive')
        result[name]=dict(samples=a,noise=noise,values=[median(a[0]),median(a[1]),median(sum(a,[])),q[0],q[-1],100*noise,*stage])
    return result

def edge(folder,data,mode,parent,name,strategy):
    a,b=data[parent],data[name]
    rounds=[dict(parent_ok=True,child_ok=True,parent_us=x,child_us=y) for x,y in zip(a['samples'],b['samples'])]
    out=ev/'steps'/f'{folder.name}-{mode}-{parent}-{name}.json'
    out.parent.mkdir(exist_ok=True)
    doc=dict(parent=os.path.relpath(src[parent],out.parent),child=os.path.relpath(src[name],out.parent),
             strategy=strategy,cases={mode:dict(noise=max(a['noise'],b['noise']),rounds=rounds)})
    out.write_text(json.dumps(doc)+'\n')
    
def main():
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('batch mode version forward_us reverse_us median_us p10_us p90_us AA_pct select_us repair_us'.split())
    edges=json.loads((root/'tools/edges.json').read_text())
    for folder in sorted(ev.iterdir()):
        if not folder.is_dir() or folder.name=="sgpr-waves":continue
        for file in folder.glob('*.sha'):
            if file==ev/"hot/compare.sha":continue  # fixture hashes audited by hot_report.py

            verify(file,src[file.stem])
        for f in sorted(folder.glob('forward-?.log')):
            mode=f.stem[-1]
            data=samples(folder,mode)
            for name,r in data.items():
                writer.writerow([folder.name,mode,name,*[round(x,4) if x!='' else '' for x in r['values']]])
            for case,parent,child,strategy in edges.get(folder.name,[]):
                if case==mode:
                    edge(folder,data,mode,parent,child,strategy)
if __name__=='__main__':
    main()
