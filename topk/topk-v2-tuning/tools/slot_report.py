"""Check direct-repair marker lifetime at both ends of the LDS window."""
from pathlib import Path
import json
ev=Path(__file__).resolve().parents[1]/'evidence'
h,*rows=map(json.loads,(ev/'verify/slots.jsonl').read_text().splitlines())
assert 'pci_bus_id=134,' in h['device'] and 'gfx938' in h['device']
assert h['rows']==112 and h['indices']==229376
names=['bw2']+['cb'+str(i) for i in range(7)]
assert [r['name'] for r in rows]==names
print('# 精确窗口与标记槽的复用\n')
print('第一阶段用 selected 共享数组暂存计数。旧版为行标记保留开头两个槽。新版让线程 0 先读出这两个值，再由同一线程写入初始标记。确定目标键的线程必须等待排名阶段的屏障后再更新标记。每块仍用 27392 B 共享内存。\n')
print('每个距离用两个符号、8 个行起点。表中为产生精确键标记的行数，每次分别检查排序键和剩余名额，独立重放 3 次。另一次全程运行对照 229376 个稳定排序索引及输入、队列和边界哨兵。\n')
distances=[0,1,2,2045,2046,2047,2048]
print('| 版本 | '+' | '.join(map(str,distances))+' |')
print('|---|'+'---:|'*len(distances))
for result in rows:
    n=result['name']
    assert result['exact'] and result['repeats']==3
    limit=2046 if n in ('bw2','cb0','cb4') else 2048
    assert result['digest']==(ev/('r69' if n=='bw2' else 'r74')/(n+'.sha')).read_text().splitlines()[1].split()[0]
    assert result['hits']=={str(k):16 if k<limit else 0 for k in distances}
    print('| '+n+' | '+' | '.join(str(result['hits'][str(k)]) for k in distances)+' |')
print('\n[构造方法](tools/slot_cases.py) · [实测](evidence/verify/slots.jsonl) · [常规输入](round74.md)')
