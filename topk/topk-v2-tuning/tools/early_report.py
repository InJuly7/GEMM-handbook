"""Audit both stages, including CPU reconstruction of compressed rows."""
from summarize import samples,ev
import csv,json
import sys
number=int(sys.argv[1]) if len(sys.argv)>1 else 86
prefix,file,description={
 86:('cn','early-cases','仍然保留原有溢出队列和第 0 到 3 项头部，提示的第 24 位表示已排序。cn0、cn1、cn2 分别把前 8、128、2048 个逻辑索引两两打包，其余直接写入。cn3 到 cn5 跳过了四段采样。未命中时回到完整修复。'),
 92:('ct','once-cases','ct0 到 ct5 均使用一行一块，选择时打包前 8 项。ct0、ct1 采样系数为 128，ct2、ct3 跳过采样，ct4、ct5 的系数为 256 和 320。只有 ct0 和 ct3 在失败时重新尝试压缩窗口，其他版本直接做精确的基数选择。'),
 93:('cu','finish-cases','保留计数和队列行号，直接写完所有已解出的行。修复时对列表和全行扫描都检查 -2。cu0 至 cu3 分别为系数 128、不采样、256、320。cu4 保留重试，cu5 从同一线程写相邻两个索引。'),
 94:('cv','cv-finish-cases','cv0 到 cv2 先尝试窗口，失败时用首对相等分数、平台下限或首尾择高作为候选。cv3、cv4 先核验平台候选，失败时分别重读或保留缓存。cv5 先核验首尾择高并复用缓存。使用全量更高及相等数量证明名次。'),
 95:('cw','cw-finish-cases','cw0 到 cw2 在 cu0 上分别使用 4096 键打包计数、8192 键打包计数和 4096 键独立计数。cw3 到 cw5 同样扩大 cv4 的窗口。每个 16 位计数的上限为压缩行的有效长度 12288。'),
 96:('cx','cx-finish-cases','cx0 到 cx2 根据 8、16、64 个位置的采样决定是否移动窗口。cx3 到 cx5 先尝试同分候选。每个窗口覆盖连续的 4096 个键，高于窗口且同桶的项合并到首个计数中。写回前核验实际更高和同分数量。')
}[number]
batch=f'r{number}'
pmc='p29' if number==86 else f'p{number-58}'
packed=number<=92
script='early_cases' if packed else 'finish_cases'
summary,*runs=map(json.loads,(ev/f'verify/{file}.jsonl').read_text().splitlines())
assert summary['rows']==544 and 'pci_bus_id=134,' in summary['device'] and 'gfx938' in summary['device']
sizes=(47,72,544) if packed else (47,72,73,544)
assert [(r['size'],r['lib']) for r in runs]==[(z,f'{prefix}{i}') for z in sizes for i in range(6)]
key='decoded' if packed else 'complete'
for i,r in enumerate(runs):
    lib=r['lib']
    assert r['digest']==(ev/batch/(lib+'.sha')).read_text().splitlines()[1].split()[0]
    assert r['exact'] and 0<r[key]<r['size']
    if packed:assert r['pack']==((8,128,2048)[i%3] if number==86 else 8)
    else:assert r['cap']==min(r['size'],72)
if number==86:
    for i in range(0,18,3):assert len({r['decoded'] for r in runs[i:i+3]})==1
print('# 在选择阶段完成压缩行的精确排序\n')
print(description+'\n')
print('## 分阶段核验\n')
print(('独立 CPU 程序先按头部和打包内容还原索引，再检查 GPU 分两次调用的输出以及完整调用。' if packed else '先检查已写完的全部索引，再将已完成行的分数清零，核对修复后的索引、队列和恢复原输入后的完整调用。')+'表中是可在选择阶段解出结果的行数。各组都同时含提前解出和常规修复两种行。\n')
print('| 版本 | 打包数量 | '+' | '.join(f'{n} 行' for n in sizes)+' |')
print('|---|'+'---:|'*(1+len(sizes)))
for i in range(6):
    print('| '+' | '.join([runs[i]['lib'],str(runs[i].get('pack',0))]+[str(r[key]) for r in runs[i::6]])+' |')
def read(name):
    with (ev/name).open() as f:return list(csv.DictReader(f))
p={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
m={(r['version'],r['stage']):r for r in read('counters.csv') if r['batch']==pmc}
t=samples(ev/batch,'C')
assert set(t)==set(n for n,k in m)
print('\n## C 的时间与两阶段开销\n')
print('完整调用取两序合并中位数。KDA 取独立的 24 对时间戳。计数器分别列出选择与修复的值。\n')
print('| 版本 | 完整 μs | 选择 μs | 修复 μs | 读指令 | 写指令 | 读 MiB 估算 | 写 MiB 估算 |')
print('|---|'+'---:|'*7)
for n in t:
    assert p[n]['pairs']=='24'
    fields=[n,f"{t[n]['values'][2]:.2f}",p[n]['select_us'],p[n]['repair_us']]
    for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','read_bytes_model','write_bytes_model'):
        def value(stage):
            v=m[n,stage][k]
            return f'{int(v)/2**20:.2f}' if 'bytes' in k else v
        fields.append(' / '.join(value(stage) for stage in ('ragged','repair')))
    print('| '+' | '.join(fields)+' |')
print(f'\n[分阶段核验](tools/{script}.py) · [原始核验记录](evidence/verify/{file}.jsonl) · [计数器](evidence/{pmc}/)')
