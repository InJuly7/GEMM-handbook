"""Verify hashes of the differential rank probe and independent exact-cutoff checks."""
import json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
if 'anchor' in sys.argv:
    h,*rows=map(json.loads,(ev/'verify/anchor-r55.jsonl').read_text().splitlines())
    assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
    assert [r['name'] for r in rows]==['bi0','bi1','bi2','bi3']
    for r in rows:
        lib=r['name']
        assert r['digest']==(ev/'r55'/(lib+'.sha')).read_text().splitlines()[1].split()[0]
        assert r['rows']==128 and r['indices']==262144 and r['exact']
        hist=r['matched']
        assert all(0<=int(k)<2048 and v>=1 for k,v in hist.items()) and '2047' in hist
        assert hist==rows[0]['matched'] and 0<sum(hist.values())<=128
        print(lib,sum(hist.values()),'certified rows, checked all 262144 indices')
if 'ranks' in sys.argv:
    folder=ev/'ranks'
    pairs=[l.split() for l in (folder/'manifest').read_text().splitlines()]
    valid=(folder/'digests.log').read_text().splitlines()
    assert valid==[f+': OK' for h,f in pairs]
    assert len(pairs)==12 and len(dict((f,h) for h,f in pairs))==12
    for h,f in pairs:
        if f.startswith('ranks/'):continue
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
    assert (folder/'checks.log').read_text().splitlines()==[
        f'../src/bj{i}.cu 2097152 lanes prefix and total match' for i in range(5)]
    print('all 5 probes match the CPU prefix and total in all 2097152 lanes')
batch=next((k for k in ('r76','r70','r66','r63') if k in sys.argv),'r59')
group=['bm0','bm1','bm2'] if batch=='r59' else [('bq' if batch=='r63' else 'bt')+str(i) for i in range(6)]
if batch=='r70':group=['bx'+str(i) for i in range(4)]
if batch=='r76':group=['cd'+str(i) for i in range(4)]
if 'list' in sys.argv:
    h,*rows=map(json.loads,(ev/f'verify/list-{batch}.jsonl').read_text().splitlines())
    assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
    assert [r['name'] for r in rows]==group
    for r in rows:
        lib=r['name']
        assert r['digest']==(ev/batch/(lib+'.sha')).read_text().splitlines()[1].split()[0]
        assert r['rows']==88 and r['indices']==180224 and r['exact']
        sizes=r['sizes']
        assert {0,1,31,32,63,64,65,511,512,513,1023,1024}<=set(sizes)
        assert len(sizes)==80 and sizes==rows[0]['sizes'] and max(sizes)==1024 and min(sizes)==0
        print(lib,len(sizes),'certified sparse lists, checked all 180224 indices')
if 'tail' in sys.argv:
    h,*rows=map(json.loads,(ev/f'verify/tail-{batch}.jsonl').read_text().splitlines())
    assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
    assert [r['name'] for r in rows]==(['bi2'] if batch=='r59' else [])+group
    for r in rows:
        lib=r['name']
        assert r['digest']==(ev/('r55' if lib=='bi2' else batch)/(lib+'.sha')).read_text().splitlines()[1].split()[0]
        assert r['rows']==80 and r['indices']==163840 and r['exact'] and r['starts']==list(range(8))
        print(lib,'retained all 80 last-element winners, checked 163840 indices')
    path=ev/'quarantine/list-first'
    assert hashlib.sha256((path/'bm0-before.cu.txt').read_bytes()).hexdigest()==(path/'digests.txt').read_text().split()[0]
