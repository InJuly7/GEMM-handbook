"""Inspect actual residency, timestamp costs and vector reads with the grid held fixed."""
from summarize import samples,ev
import csv,re,hashlib,gzip
def read(f):
    with (ev/f).open() as src:return list(csv.DictReader(src))
p={(r['mode'],r['version']):r for r in read('paths.csv')}
pmc={(r['mode'],r['version']):r for r in read('counters.csv') if r['batch'] in ('p31','headers') and r['stage']=='repair'}
r={v['library']:v for v in read('verify/resources.csv') if v['stage']=='repair'}
data={m:samples(ev/'r89',m) for m in 'CPW'}
resident={}
for mode,d in data.items():
    for order in ('forward','reverse'):
        lines=(ev/'r89'/f'{order}-{mode}.log').read_text().splitlines()
        for n in d:
            z,=[s.split() for s in lines if s.startswith('ok ./'+n+'.so ')]
            assert z[2:4]==['850' if mode=='C' else '0','1753088']
            assert z[14:]==['capacity','72','blocks','856']
            assert resident.setdefault(n,z[13])==z[13]
            assert p[mode,n]['pairs']=='24'
print('# 每行只处理一次与行头读取\n')
print('所有版本均启动 856 个修复块，队列容量为 72。cq0 把每块只会执行一次的外循环改成条件判断。cq1 改为各波直接检查行标记。cq2 利用首次写回前必经的同步。cq3 传入标量行头。cq4 和 cq5 尝试一次读四项，输出未对齐时保留普通读取，前者保留额外屏障。cq6 再对空队列提前返回。\n')
print('单行版本依赖修复块数等于行数。若减小网格，必须恢复跨步循环，并在共享内存复用前同步。表中驻留上限来自 HIP 占用查询，实际活跃块数会变化。\n')
print('| 版本 | VGPR | SGPR | SGPR 溢出 | LDS 字节 | 每 CU 驻留上限 | 代码字节 | C 读指令 | C LDS 指令 | C 屏障等待 |')
print('|---|'+'---:|'*9)
for n in data['C']:
    record=r[n]
    code=gzip.decompress((ev/'selector'/(n+'.s.gz')).read_bytes())
    assert hashlib.sha256(code).hexdigest()==record['isa_sha256']
    assert b'topk_repair_kernel' in code.split(b'.Lfunc_end0:',1)[0]
    size=re.search(rb'; codeLenInByte = (\d+)',code)[1].decode()
    fields=[n]+[record[k] for k in ('vgpr_count','sgpr_count','sgpr_spill_count','group_segment_fixed_size')]
    fields+=[resident[n],size]+[pmc['C',n][k] for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_LDS','SQ_WAIT_BARRIER')]
    print('| '+' | '.join(fields)+' |')
for m,d in data.items():
    print('\n## '+m+(' 高溢出' if m=='C' else ' 空队列')+'\n')
    print('| 版本 | 完整调用 μs | 选择 μs | 修复 μs | 跨度 μs | 读指令 | 写指令 |')
    print('|---|'+'---:|'*6)
    for n,v in d.items():
        fields=[n,f"{v['values'][2]:.2f}"]+[p[m,n][k] for k in ('select_us','repair_us','span_us')]
        fields+=[pmc[m,n][k] for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR')]
        print('| '+' | '.join(fields)+' |')
print('\n独立 KDA 时间由 24 对时间戳得到。空修复仍读取队列计数，向量读指令不覆盖标量读。完整调用、时间戳和计数器各自采集。\n')
print('[两序判定](round89.md) · [对齐验证](evidence/verify/align-r89.txt) · [连续 100 次复用](evidence/verify/repeat-r89.log) · [卡 6 网格对照](../topk-v2-select/staging/grid/README.md)')
