"""Cross-check standalone sources, HIP binary digests and both independent NumPy runs."""
from digests import verify
from pathlib import Path

root = Path(__file__).resolve().parents[1]
ev = root/'evidence'
sources = {p.stem: p for p in (root/'src').glob('*.cu')}
hashes={}
for sha in ev.glob('*/*.sha'):
    if sha.stem not in sources: continue
    src,lib,isa = [line.split() for line in sha.read_text().splitlines()]
    path=sources[sha.stem]
    verify(sha,path)
    assert lib[1]==sha.stem+'.so' and isa[1]==sha.stem+'.s'
    assert path.read_text().count('int main(')==1
    assert hashes.setdefault(lib[1], lib[0])==lib[0]
assert set(hashes)=={name+'.so' for name in sources}
for kind,checks in [('standard',[(1064960,[143,143,24,24])]), ('runs',[(786432,[40,40,115,115]),(86016,[1,1,15,15])])]:
    covered=set()
    for log in sorted((ev/'verify').glob('*'+kind+'.log')):
        lines=log.read_text().splitlines()
        assert len(lines)%len(checks)==0
        size=len(lines)//len(checks)-2
        lines=iter(lines)
        for n,counts in checks:
            desc=next(lines)
            assert 'gfx938' in desc and 'pci_bus_id=134,' in desc
            assert next(lines).endswith(f'indices per library {n}')
            seen=set()
            for i in range(size):
                lib,digest,status,*queue=next(lines).split()
                assert digest==hashes[lib] and status=='ok' and list(map(int,queue))==counts,lib
                seen.add(lib)
            assert len(seen)==size
            if n==checks[0][0]:
                group=seen
            assert group==seen
            print(log.name,size,'libraries',n,'indices per library, all exact')
        covered.update(group)
    assert covered==set(hashes),set(hashes)-covered
print(len(hashes),'verified trials')

def gpu_info(line):
    assert 'gfx938' in line and 'pci_bus_id=134,' in line

for log in sorted((ev/'verify').glob('repeat*.log')):
    head,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert lines
    for line in lines:
        lib,sha,*rest=line.split()
        if lib in hashes: assert sha==hashes[lib]
        else:
            assert sha in {f.read_text().splitlines()[1].split()[0] for f in ev.glob('*/'+Path(lib).stem+'.sha')}
        assert rest==['100','calls','39321600','indices','ok']
    print(log.name,len(lines),'libraries, 100 launches each, all exact')
for log in sorted((ev/'verify').glob('plateaus*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [140, 140, 560, 560] indices per library 2867200'
    assert lines
    for line in lines:
        lib,sha,*rest=line.split()
        assert hashes[lib]==sha and rest==['ok','134','134','536','536']
    print(log.name,len(lines),'libraries, 700 rows each with and without offsets into score rows, all exact')
for log in sorted((ev/'verify').glob('window*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [1, 1, 216, 216] indices per library 888832'
    assert lines
    for line in lines:
        lib,sha,*rest=line.split()
        assert hashes[lib]==sha and rest==['ok','1','1','216','216']
    print(log.name,len(lines),'libraries, 888832 exact indices per library')
for log in sorted((ev/'verify').glob('frontier*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [210, 210, 526, 526] indices per library 3014656'
    assert lines
    for line in lines:
        lib,sha,*rest=line.split()
        assert hashes[lib]==sha and rest==['ok','202','202','506','506']
    print(log.name,len(lines),'libraries, 3014656 prefix boundary indices per library, all exact')

partner=(ev/'partner/b32.sha')
verify(partner,root.parent/'topk-v2-select/cross/src/b32.cu')
extended={**hashes,'b32.so':partner.read_text().splitlines()[1].split()[0]}
for log in sorted((ev/'verify').glob('extended-frontier*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [210, 210, 527, 527] indices per library 3018752'
    expected=(set('ak2 b32 at4 as4'.split()) | {v for v in sources if v[:2] in ('au','av','aw')}
              if log.stem=='extended-frontier' else {p.stem for p in (ev/log.stem.split('-')[-1]).glob('*.sha')})
    assert len(lines)==len(expected)>0 and {Path(line.split()[0]).stem for line in lines}==expected
    for line in lines:
        lib,sha,*rest=line.split()
        assert extended[lib]==sha and rest==['ok','202','202','507','507']
    print(log.name,len(lines),'libraries, 3018752 prefix boundary indices per library, all exact')
for log in sorted((ev/'verify').glob('compact-*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [1, 1, 416, 416] indices per library 1708032'
    expected={f.stem+'.so' for f in (ev/log.stem.split('-')[-1]).glob('*.sha')}
    assert len(lines)==len(expected)>0 and {line.split()[0] for line in lines}==expected
    for line in lines:
        lib,sha,*rest=line.split()
        assert hashes[lib]==sha and rest==['ok','1','1','416','416']
    print(log.name,len(lines),'libraries, 1708032 exact indices per library after compression')
for log in sorted((ev/'verify').glob('probe-*.log')):
    head,info,*lines=log.read_text().splitlines()
    gpu_info(head)
    assert info=='rows [1, 1, 280, 280] indices per library 1150976'
    expected={'aw1.so','ax2.so','av3.so'} | {f.stem+'.so' for f in (ev/log.stem.split('-')[-1]).glob('*.sha')}
    assert len(lines)==len(expected)>0 and {line.split()[0] for line in lines}==expected
    for line in lines:
        lib,sha,*rest=line.split()
        assert hashes[lib]==sha and rest==['ok','1','1','240','240']
    print(log.name,len(lines),'libraries, 1150976 exact indices per library with deceptive probes')

import json
header,*groups=map(json.loads,(ev/'verify/mixed-routes.jsonl').read_text().splitlines())
gpu_info(header['device'])
assert header['sha256']=={n:hashes[n+'.so'] for n in ('aw1','ay3')}
assert [g['group'] for g in groups]==[192,384,'control']
for group in groups:
    count=group['group']
    routes=group['routes']
    assert group['equal'] is True and all(isinstance(n,int) and n>0 for n in routes.values())
    assert sum(routes.values())==group['rows']==(192 if count=='control' else 384)
    if count=='control':
        assert routes=={'resolved':192}
    else:
        assert routes.get('no_repair',0)==384-count
        assert set(routes)<={'no_repair','large','uncompressed','declined'}
    print('mixed',count,'aw1 ay3 metadata equal, replay',routes)

# An incomplete transfer can leave a CSV that parses, but lacks the last
# batch. Require both launches and match reported storage to the exact build.
import csv
from scratch import scratch
expected={(p.parent.name,p.stem,stage) for p in ev.glob('*/*.sha')
          if p.parent.name=='partner' or p.parent.name.startswith('r') and
             p.parent.name[1:].isdigit() and int(p.parent.name[1:])>=22
          for stage in ('ragged','repair')}
seen=set()
with (ev/'verify/resources.csv').open() as stream:
    for entry in csv.DictReader(stream):
        b,v,k=key=(entry['batch'],entry['library'],entry['stage'])
        assert key not in seen and key in expected,key
        seen.add(key)
        assert entry['isa_sha256']==(ev/b/(v+'.sha')).read_text().splitlines()[2].split()[0]
        if b=='partner' or int(b[1:])<65:continue
        fields=[entry[f] for f in ('vgpr_count','group_segment_fixed_size','private_segment_fixed_size')]
        assert int(fields[-1])==scratch(v,k)
        logs=sorted((ev/b).glob('*-?.log'))
        assert logs
        for f in logs:
            rows=[l.split() for l in f.read_text().splitlines() if l.startswith('ok ./'+v+'.so ')]
            row,=rows
            start=5 if k=='ragged' else 10
            assert row[start-1]=='resource' and row[start:start+3]==fields,(f,v,k)
assert seen==expected,expected-seen
print(len(seen)//2,'library builds with complete, hash-matched stage metadata')
