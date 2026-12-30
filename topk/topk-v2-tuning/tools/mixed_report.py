from pathlib import Path
import json,sys
from statistics import median,mean
root=Path(__file__).resolve().parents[1]
logs=root/'evidence'
tag=sys.argv[1] if len(sys.argv)>1 else ''
file='mixed'+('-'+tag if tag else '')+'.jsonl'
rounds=31 if tag in ('repeat','guard','grouped','prefetch','assembly','scatter','packing','general','issue','livetest','earlytest','choice') else 11
header,*data=[json.loads(l) for l in (logs/'verify'/file).read_text().splitlines()]
names=list(header['sha256'])
ref='cc3' if tag=='general' else 'bz4' if tag=='packing' else 'bs3' if tag=='scatter' else 'bn4' if tag=='assembly' else names[-1]
for name,digest in header['sha256'].items():
    assert digest in {p.read_text().splitlines()[1].split()[0] for p in logs.glob('*/'+name+'.sha')}
assert [d['overflow'] for d in data]==[0,36,72,73,192,384]
assert len({d['elements'] for d in data})==1
print('# 混合行长与分数 · μs\n')
print(f'固定 384 行，长度分别从 4–8K、8–16K、16–32K、32–64K 和 64–128K 区间随机选取。分数组合含连续随机数、相同分数、近邻浮点值、稀疏赢家和零值。72 是压缩队列的容量，超过时扫描行标记。每批先后各对一次 NumPy 稳定排序。默认 HIP 流，每序计 {rounds} 个 A 和 {rounds} 个 A′ 样本，每个样本取三次调用的均值。\n')
print('| 溢出行 | '+' | '.join(names)+f' | {ref} 对 q09 节时 | 最大 A/A 噪声 |')
print('|'+'---:|'*(len(names)+3))
for row in data:
    assert row['checked'] and row['rows']==384
    a=row['samples_us']
    assert all(len(x)==rounds and min(x)>0 for groups in a.values() for pair in groups for x in pair)
    med=[median(a[name][0][0]+a[name][1][0]) for name in names]
    noise=max(abs(median(y)/median(x)-1) for groups in a.values() for x,y in groups)
    gains=[1-median(y[0])/median(x[0]) for x,y in zip(a['q09'],a[ref])]
    print('|',row['overflow'],'|',' | '.join(f'{t:.2f}' for t in med),'|',f'{mean(gains):+.2%}','|',f'{noise:.2%}','|')

if tag=='final':
    print('\n36 行溢出时最大 A/A 差异达 33.6%，该组请看[独立 31 轮重测](mixed-repeat.md)。')
print(f'\n[样本与二进制摘要](evidence/verify/{file}) · [运行脚本](tools/mixed.py)')

if tag in ('compact','guard','grouped','prefetch','assembly','scatter','packing','general','issue','livetest','earlytest','choice'):
    for parent in (('aw1','bs3','ci0','cq1') if tag=='choice' else ('aw1','bs3') if tag in ('packing','general','issue','livetest','earlytest','choice') else ('aw1','bn4') if tag=='scatter' else ('aw1',)):
        print(f'\n## 与 {parent} 的同批对照\n')
        print('两序各自对 A 样本取中位数。比较使用双方各序的最大 A/A 偏差。交换双方后同样检查回退。\n')
        print('| 溢出行 | 版本 | 正序节时 | 逆序节时 | 平均 | 两版最大 A/A | 判定 |')
        print('|---:|---|---:|---:|---:|---:|---|')
        for row in data:
            a=row['samples_us']
            for n in names[names.index(parent)+1:]:
                x,y=a[parent],a[n]
                g=[1-median(j[0])/median(i[0]) for i,j in zip(x,y)]
                b=[1-median(i[0])/median(j[0]) for i,j in zip(x,y)]
                noise=max(abs(median(j)/median(i)-1) for arm in (x,y) for i,j in arm)
                passed=lambda ts: min(ts)>noise and mean(ts)>.005
                label='提速' if passed(g) else '回退' if passed(b) else '未分出'
                vals=[str(row['overflow']),n]+[f'{p:+.2%}' for p in (*g,mean(g))]+[f'{noise:.2%}',label]
                print('| '+' | '.join(vals)+' |')

if tag=='guard':
    _,*groups=map(json.loads,(logs/'verify/mixed-routes.jsonl').read_text().splitlines())
    print('\n## 混合输入实际触发情况\n')
    print('同一批输入单独启动选择核，取 aw1 和 ay3 的逐行前四个输出槽并比对，再启动修复核与 NumPy 核验。根据这些选择结果在 CPU 重放 ay3 的分支条件。下表记录行数，正对照为 8192 项稠密近邻前缀。\n')
    print('| 溢出行 | 无需修复 | 未压缩 | 超过缓存 | 采样拒绝 | 缓存完成 |')
    print('|---|---:|---:|---:|---:|---:|')
    for g in groups:
        print('|',g['group'] if type(g['group'])==int else '正对照','|',' | '.join(str(g['routes'].get(k,0)) for k in ('no_repair','uncompressed','large','declined','resolved')),'|')
    print('\n两组混合输入的选择元数据逐行相同，缓存没有完成任何一行。仅部分行会多做探测，无法单独归因全部回退。见[复验记录](evidence/verify/mixed-routes.jsonl)和[重放逻辑](tools/mixed_routes.py)。')
