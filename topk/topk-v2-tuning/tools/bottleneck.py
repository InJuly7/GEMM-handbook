"""Summarize single-card KDA spans and same-batch counter deltas."""
from summarize import samples,ev
import csv
from statistics import median,mean
def load(f):
    with (ev/f).open() as stream:return list(csv.DictReader(stream))
paths={(r['mode'],r['version']):r for r in load('paths.csv')}
metrics={(r['batch'],r['mode'],r['stage'],r['version']):r for r in load('counters.csv')}
probe=(ev/'verify/read.txt').read_text().splitlines()
assert 'pci 86' in probe[0] and '13696 checksums, bytes 447342176' in probe[-1]
assert len(probe)==43 and round(median(float(x.split()[2]) for x in probe[1:-1]),3)==289.12
print('# 当前关键瓶颈 · 4 号卡\n')
print('C 主要耗在选择阶段。D、J 主要耗在修复阶段。高频同分行还取决于补足第 2048 名时是否需要重新读分数。\n')
print('| 输入 | 版本 | 选择 μs | 修复 μs | 路径跨度 μs | 修复占比 | 修复减半预计节时 |')
print('|---|---|---:|---:|---:|---:|---:|')
for mode,versions in [('C',['bs3','cc3','ci0','ck3','ck5','cq1','cq4','cn1','cn3']),('D',['bs3','ci0','bw2']),('J',['bs3','ci0','bw2']),('de',['ci0','cm0']),('df',['ci0','cm0']),('sl',['cm0','cr2']),('sm',['cm0','cr2'])]:
    for n in versions:
        r=paths[mode,n]
        assert r['pairs']=='24'
        fraction=float(r['repair_pct'])
        print('| '+mode+' | '+n+' | '+' | '.join(f"{float(r[k]):.2f}" for k in ['select_us','repair_us','span_us'])+f" | {fraction:.2f}% | {fraction/2:.2f}% |")
print('\n每格基于 24 对设备时间戳，[KDA 分摊](tools/critical.py)按每对的执行区间计算，阶段与跨度分别取中位数，修复占比用累计时间。最后一列假设其他部分不变，仅用于比较优化空间。de、df 分别是 2047 和 1536 个高分的 432 行测试，末尾另有一个正无穷。sl、sm 把其余低分移到平台之下。\n')
print('## 同批完整调用与修复计数\n')
print('| 输入 | 改动 | 完整 μs | 平均节时 | 向量计算 | 读指令 | 写指令 | LDS 冲突 |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for batch,pmc,mode,a,b in [
        ('r83','p26','C','ci0','ck3'),('r83','p26','C','ci0','ck5'),
        ('r89','p31','C','ck5','cq1'),('r89','p31','C','cq1','cq4'),
        ('r86','p29','C','ci0','cn1'),('r86','p29','C','ci0','cn3'),
        ('r82','speculate','D','cc3','bw2'),('r82','speculate','J','cc3','bw2'),
        ('scorefloor/results','metrics-scorefloor','sl','cm0','cr2'),('scorefloor/results','metrics-scorefloor','sm','cm0','cr2'),
        ('direct/results','metrics-direct','de','ci0','cm0'),('direct/results','metrics-direct','df','ci0','cm0')]:
    data=samples(ev/batch,mode[-1])
    l,r=data[a],data[b]
    delta=[1-median(y)/median(x) for x,y in zip(l['samples'],r['samples'])]
    passed=mean(delta)>.005 and min(delta)>max(l['noise'],r['noise'])
    values=[mode,a+' → '+b,f"{l['values'][2]:.2f} → {r['values'][2]:.2f}",f"{mean(delta):+.2%}"+('' if passed else '†')]
    for k in ['SQ_INSTS_VALU','SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_LDS_BANK_CONFLICT']:
        u,v=[int(metrics[pmc,mode,'repair',n][k]) for n in (a,b)]
        values.append(f'{u:,}' if u==v else f'{u:,} → {v:,}')
    print('| '+' | '.join(values)+' |')
print('''
计数相同时只列一个值。† 表示双序未同时越过 A/A 偏差和平均 0.5% 门槛。完整时间包括清队列和两次启动。各组的完整调用、KDA 分段、硬件计数独立采集。

- **C 的优先方向**是减少整行处理的总耗时。[提前求解](early.md) 的 cn3 将选择增加 67.92 μs，修复减少 83.68 μs。两阶段估算读取之和从 454.63 变为 454.75 MiB，主要收益不能归因于减少总读取量。应优先检查选择阶段的压缩行统计和[失败后的重复计算](residual-early.md)。
- **C 的扫描参照**。[等形状只读探针](evidence/verify/read.txt)扫描 447342176 字节用 289.12 μs，接近 ck5 选择的 290.24 μs。这个实测参照不能当作硬件下界。[尾部长度](cross-tail.md)显示越接近三批满载，跳过空向量的收益越弱。
- **D、J 的优先方向**是避免再次扫描整行。bw2 在首次扫描同步计数精确键，降低修复全局读取，代价是选择变慢，且在[其他输入](round82.md)有回退。缺少可靠分布信息时保留通用路径。
- **同分行的优先方向**是提高候选质量。cm0 用完整掩码确认名次，猜对时避免集中计数。低分移出窗口时，[候选复算](proposal.md)预测使用平台下限可以减少重读。[第 90 轮](scorefloor.md) 的 cr2 在 sm 上把修复读指令从 163,146 降到 72,192，修复耗时从 133.76 降到 52.72 μs。

[全部时间戳分段](evidence/paths.csv) · [硬件计数](evidence/counters.csv) · [交互看板](dashboard.html)
''')
