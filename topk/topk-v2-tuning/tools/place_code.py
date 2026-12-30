"""Validate actual code ranges and byte-identical controls independently of timings."""
from summarize import ev,root
import hashlib,gzip
p=ev/'placement'
r=p/'results'
def digests(path):
    return {f:h for h,f in (s.split() for s in path.read_text().splitlines())}
for f,h in digests(r/'source.sha256').items():
    assert hashlib.sha256(((p if f.startswith('pad') else root)/f).read_bytes()).hexdigest()==h
libs=digests(r/'libs.sha256')
for n in ('ck5','cp5','pad1','pad2','pad3','pad4'):
    assert libs[n+'.so']==libs['alt'+n+'.so']
assert 'same ragged assembly region' in (ev/'verify/live-select.txt').read_text()
assert gzip.decompress((ev/'selector/ck5.s.gz').read_bytes()).count(b'@rel32@lo')==10
records={}
normalized=None
for info,fix in [(ev/'verify/selector-live.txt',ev/'verify/relocation-live.txt'),(r/'elf.txt',r/'relocations.txt')]:
    current={}
    for line in info.read_text().splitlines():
        n,lib,arch,stage,offset,addr,size,digest=line.split()
        assert 'gfx938' in arch and int(offset)-int(addr)==12288
        if n+'.so' in libs:assert libs[n+'.so']==lib
        if not n.startswith('pad'):
            assert lib in {d.read_text().splitlines()[1].split()[0] for d in ev.glob('*/'+n+'.sha')}
        value=int(addr),int(size),digest
        assert records.setdefault((n,stage),value)==value
        if stage=='ragged':current[n]=(int(addr),digest)
    for line in fix.read_text().splitlines():
        n,digest,addr,sha,*pairs=line.split()
        assert current.pop(n)==(int(addr),digest)
        assert len(pairs)==10 and {x.split(':')[1] for x in pairs}=={'2944'}
        if normalized is None: normalized=(sha,pairs)
        assert normalized==(sha,pairs)
    assert not current
for i in range(1,5):
    n=f'pad{i}'
    assert records[n,'repair']==records['ck5','repair']
    assert records[n,'ragged'][0]==records['ck5','ragged'][0]+256*i
assert records['pad1','ragged']==records['cp5','ragged']
print('# 控制选择核在代码段中的位置\n')
print('ck5 与 cp5 的选择核汇编一致，链接后入口相差 256 字节。10 个不同的 32 位字都位于相对寻址序列中。还原目标地址后均指向 2944，全部指令区摘要一致。表中地址为设备 ELF 内的虚拟地址，摘要仅展示前 12 位。\n')
print('| 库 | 选择地址 | 选择字节 | 选择 SHA256 | 修复地址 | 修复字节 | 修复 SHA256 |')
print('|---|---:|---:|---|---:|---:|---|')
for n in ('ci0','ck3','ck5','cp1','cp5','pad1','pad2','pad3','pad4'):
    fields=[n]
    for stage in ('ragged','repair'):
        a,b,c=records[n,stage]
        fields.extend([str(a),str(b),c[:12]])
    print('| '+' | '.join(fields)+' |')
print('\npad1 至 pad4 仅在 ck5 加入不调用的设备函数。pad1 与 cp5 的选择指令逐字节相同，与 ck5 的修复指令逐字节相同。相对寻址核验只适用于这批编译结果。机器码相同不能保证不同加载位置的耗时一致。\n')
print('[汇编](evidence/verify/live-select.txt) · [原始库](evidence/verify/selector-live.txt) · [位置对照](evidence/placement/results/elf.txt) · [相对地址](evidence/placement/results/relocations.txt) · [设备指令提取](tools/selector_elf.py) · [地址核验](tools/relocations.py)')
