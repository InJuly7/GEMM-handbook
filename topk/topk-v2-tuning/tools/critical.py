"""Use KDA's unmodified critical-path attribution on ROCProfiler intervals, in ns."""
import csv
from scratch import scratch
import hashlib
import re
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parents[1] / "third-party/kda/engine/skills/engine-profiling/tools/steady"))
import crit_path

ev=root/'evidence'
hosts={s.split()[0] for p in ev.glob('*/env.log')
       for s in p.read_text().splitlines() if s.endswith('  bench')}

def analyze(path):
    mode,name=path.parent.name,path.stem
    log=path.with_suffix('.log').read_text()
    assert path.with_suffix('.exit').read_text().strip()=='0'
    assert not re.search('terminated by signal|segmentation fault|error:|failed to load|corrupted|traceback|\\[error\\]',log,re.I)
    sparse=mode in ('J256','J1024')
    hot=mode in ("a","b","e","f","l","m")
    batch=432 if hot else 144 if mode=='L' or sparse else 856
    actual='J' if sparse else mode
    assert f'mode {actual} rows {batch} ' in log and '78 contexts collected' in log
    expected=850 if mode=='C' else 0 if mode in ('A','O','R','T','F','M','Q','P','W') else batch
    assert f'ok ./{name}.so {expected} {batch*2048} ' in log
    host,lib=[s.split() for s in path.with_suffix('.hash').read_text().splitlines()]
    assert host[1]=='bench' and lib[1]==name+'.so'
    if hot:
        assert 'stride 32788' in log
        assert [host[0],'driver'] in [line.split() for line in (ev/'hot/results/manifest').read_text().splitlines()]
    elif sparse:
        assert f'sweep width 524288 spacing {mode[1:]}' in log and 'stride 524292' in log
        script,binary=[s.split() for s in (path.parent/'sweep.sha256').read_text().splitlines()]
        assert script==[hashlib.sha256((root/'tools/sparse_stamps.sh').read_bytes()).hexdigest(),'tools/sparse_stamps.sh']
        assert binary==[host[0],'anchorwide/bench']
        assert binary in [s.split() for s in (ev/'anchorwide/digests').read_text().splitlines()]
    else:
        assert host[0] in hosts
    digest=lib[0]
    assert digest in {d.read_text().splitlines()[1].split()[0] for d in ev.glob('*/'+name+'.sha')},name
    assert [r.split()[1:4] for r in log.splitlines() if r.startswith('time ')]==[
        [f'./{name}.so',str(t),str((t+j)%2)] for t in range(4) for j in range(2)]
    assert [r.split()[1:3] for r in log.splitlines() if r.startswith('stage ')]==[
        [f'./{name}.so',str(t)] for t in range(9)]
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==78 and len({r['pid'] for r in rows})==1
    ops=[]
    previous=-1
    obj={}
    for i,row in enumerate(rows):
        stage=('select','repair')[i%2]
        assert int(row['Index'])==i and int(row['queue-index'])>previous
        previous=int(row['queue-index'])
        kernel=('ragged','repair')[i%2]
        assert 'topk_'+kernel+'_kernel' in row['KernelName']
        assert (int(row['gpu-id']),int(row['wgr']),int(row['wave_size']),int(row['grd']),int(row['scr']))==(6,1024,64,batch*1024,scratch(name,kernel))
        assert row['obj']==obj.setdefault(stage,row['obj'])
        start,end=int(row['BeginNs']),int(row['EndNs'])
        assert 0<start<end
        ops.append((start,end,stage,row['queue-id']))
    assert len(set(obj.values()))==2
    return describe(path,ops)

def describe(path,ops):
    ops.sort()
    # 1 verification, 5 warmups, 6 launches per timing round, 9 stage pairs.
    assert len(ops) % 2 == 0 and (len(ops)//2 - 15) % 6 == 0
    assert len({op[3] for op in ops}) == 1
    data = []
    for i in range(12,len(ops)-18,2):
        pair = ops[i:i+2]
        assert [k[2] for k in pair] == ["select", "repair"]
        origin = pair[0][0]
        span, idle, charge, gap_idle, gap_busy = crit_path.attribute(
            [(a-origin,b-origin,name,stream) for a,b,name,stream in pair])
        assert gap_busy == 0 and idle == gap_idle and sum(charge.values()) + idle == span, (pair,span, idle, charge, gap_idle, gap_busy)
        data.append([span, charge["select"], charge["repair"], idle])
    assert data
    return [path.name.split('.')[0], len(data), *(round(median(col)/1000, 3) for col in zip(*data)),
            round(100*sum(x[2] for x in data)/sum(x[0] for x in data),2)]

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    header=['version','pairs','span_us','select_us','repair_us','gap_us','repair_pct']
    focus=len(sys.argv)>1
    out.writerow((['mode'] if focus else [])+header)
    files=sorted((ev/'stamps').glob('*/*.csv' if focus else 'C/*.csv'))
    if focus:
        for folder in ("hot","outside","direct","scorefloor","cachedrank","fusedrank"):
            files.extend(sorted((ev/folder/"stamps").glob("*/*.csv")))
    assert files
    for path in files:
        out.writerow(([{"outside":"o","direct":"d","scorefloor":"s","cachedrank":"k","fusedrank":"v"}.get(path.parents[2].name,"")+path.parent.name] if focus else [])+analyze(path))
