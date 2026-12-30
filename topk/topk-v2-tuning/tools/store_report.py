"""Bind scratch, machine stores and staged output counters to the measured libraries."""
import csv,gzip,hashlib,re,sys
from summarize import ev,samples
def read(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
round=sys.argv[1]
tag,prefix,refs,count={'r72':('p19','bz',['bs3','bu1'],7),'r73':('p20','ca',['bs3','bv0','bv1'],6)}[round]
names=refs+[prefix+str(i) for i in range(count)]
t=samples(ev/round,'C')
m={r['version']:r for r in read('counters.csv') if r['batch']==tag and r['stage']=='repair'}
p={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
r={v['library']:v for v in read('verify/resources.csv') if v['stage']=='repair'}
assert list(m)==names
print('# '+('4096 键计数与写回' if round=='r72' else '显式向量写回')+'\n')
print('完整耗时用两序合并中位数，修复用 KDA 的 24 对调度。下表的计数来自修复核。写指令包含全部 VMEM 写，不能直接换算为输出字节。汇编列列出新增版本实际生成的写指令。\n')
print('| C 版本 | 完整 μs | 修复 μs | VGPR 溢出 | scratch B | 读指令 | 写指令 | LDS 冲突 | 汇编 |')
print('|---|'+'---:|'*7+'---|')
for n in names:
    assert p[n]['pairs']=='24'
    code='—'
    if n not in refs:
        asm=gzip.decompress((ev/'selector'/(n+'.s.gz')).read_bytes())
        assert hashlib.sha256(asm).hexdigest()==(ev/round/(n+'.sha')).read_text().splitlines()[2].split()[0]
        body=asm.split(b'.Lfunc_end0:',1)[0]
        assert b'topk_repair_kernel' in body
        stores=set(s.decode() for s in re.findall(rb'^\s*((?:flat|global|buffer|scratch)_store\w+)',body,re.M))
        assert 'global_store_dword' in stores
        if round=='r72':
            assert stores==({'global_store_dword','buffer_store_dword'} if n=='bz0' else {'global_store_dword'})
        else:
            width=2 if n in ('ca0','ca1','ca4') else 4
            op='flat' if n in ('ca1','ca3') else 'global'
            assert f'{op}_store_dwordx{width}' in stores
        code='、'.join(f'`{s}`' for s in sorted(stores))
    assert int(r[n]['private_segment_fixed_size'])==(8 if n=='bz0' else 0)
    vals=[n,f"{t[n]['values'][2]:.2f}",f"{float(p[n]['repair_us']):.2f}",r[n]['vgpr_spill_count'],r[n]['private_segment_fixed_size']]
    print('| '+' | '.join(vals+[m[n][k] for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_LDS_BANK_CONFLICT')]+[code])+' |')
if round=='r72':
    print('\nbz0 在 bu1 基础上连续写回，出现 1 个 VGPR 溢出和 8 B 私有段。bz1 先用两组计数确定目标键对，再选其中的一个。保持 64 个 VGPR，消除了这次溢出。bz2 提前发出读取，bz4 再把两项索引合在一起复制。编译器仍发出单元素写入。\n')
    print('在[第 72 轮](packed-repeat.md)，bz4 对 bs3 在 C 和 H 的优势都小于 1%。F 无需修复也有小幅变化，修复指令本身无法解释这部分变化。[分布扫描](residual-packed.md) 中，前缀 8192、距上沿 1536 和 2048 时分别节时 24.92% 和 19.00%。同长度的重复分数慢 2.38%，4096 密集前缀慢 1.96%。')
else:
    print('\n未满足向量对齐的行仍用两次标量分段写。ca0、ca1 和 ca4 每次写两项，ca2、ca3 和 ca5 写四项。ca1 和 ca3 为 volatile 对照，ca4 和 ca5 同时提前读取分数。')
print(f'\n[各组耗时](round{round[1:]}.md) · [对齐校验](evidence/verify/align-{round}.txt) · [设备汇编](evidence/selector/) · [硬件计数](evidence/{tag}/)')
