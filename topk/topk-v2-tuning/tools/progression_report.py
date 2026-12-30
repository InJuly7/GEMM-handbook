"""Check a direct top-K progression independently against cq1 header evidence."""
from summarize import samples,ev
import csv,json
names=['cq1','cu0','cv4','cw4','cx3']+['cy'+str(i) for i in range(6)]
h,*runs=map(json.loads,(ev/'verify/progression-cases.jsonl').read_text().splitlines())
assert h['rows']==192 and 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
sizes=[(47,0),(72,1),(73,2),(192,3),(192,0)]
assert [(r['size'],r['shift'],r['lib']) for r in runs]==[(z,s,n) for z,s in sizes for n in names]
for r in runs:
    n=r['lib']
    assert r['digest'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    assert r['exact'] and 0<r['proven']<r['size'] and r['complete']<=r['size']
    if n.startswith('cy'):assert r['complete']>=r['proven']
print('# 在选择阶段写完已证明的连续结果\n')
print('cq1 的完整跳过标记给出连续解的起点。cy0、cy1、cy2、cy5 分别基于 cv4、cx3、cu0、cw4，由线程分两次写出。cy3 和 cy4 在 cx3 和 cv4 上对齐时每次写四项。粗溢出计数与列表均保留。\n')
print('## 前缀、后缀、空洞与迟到的高分\n')
print('cq1 标记可连续求解的行逐行核对。每个 cy 版本都必须在选择阶段写完这些行。表内是各版本在选择阶段已写完的行数，包含其他可提前求解行。\n')
print('| 行数 | 输出偏移 B | 连续解 | '+' | '.join(names)+' |')
print('|'+'---:|'*(3+len(names)))
for size,shift in sizes:
    sub=[r for r in runs if (r['size'],r['shift'])==(size,shift)]
    assert len({r['proven'] for r in sub})==1
    print('| '+' | '.join(map(str,[size,shift*4,sub[0]['proven']]+[r['complete'] for r in sub]))+' |')
def load(name):
    with (ev/name).open() as f:return list(csv.DictReader(f))
paths={(r['mode'],r['version']):r for r in load('paths.csv')}
pmc={(r['mode'],r['version'],r['stage']):r for r in load('counters.csv') if r['batch'] in ('progression','p39')}
for m in 'IC':
    print('\n## '+m+' 两阶段对照\n')
    print('完整调用取两序合并中位数。选择和修复时间由独立的 24 对 KDA 时间戳计算。指令分别列出选择和修复的计数。\n')
    print('| 版本 | 完整 μs | 选择 μs | 修复 μs | 读指令 | 写指令 | LDS 指令 |')
    print('|---|'+'---:|'*6)
    data=samples(ev/'r97',m)
    for n in names:
        t=paths[m,n]
        assert t['pairs']=='24'
        cells=[n,f"{data[n]['values'][2]:.2f}",t['select_us'],t['repair_us']]
        for metric in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_INSTS_LDS'):
            cells.append(' / '.join(pmc[m,n,k][metric] for k in ['ragged','repair']))
        print('| '+' | '.join(cells)+' |')
print('\n[核验脚本](tools/progression_cases.py) · [逐库记录](evidence/verify/progression-cases.jsonl) · [同批对照](round97.md)')
