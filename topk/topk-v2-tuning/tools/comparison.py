"""Build paired regression table and check speedups relative to both originals."""
from statistics import median, mean
from summarize import samples, ev, root
modes = 'CHZFLDJIUNRTSMPXYKQVW'
folder = ev/'comparison'
rows=[]
def compare(a,b):
    gain=[1-median(y)/median(x) for x,y in zip(a['samples'],b['samples'])]
    noise=max(a['noise'],b['noise'])
    return mean(gain),min(gain)>noise and mean(gain)>0.005
counts=[0,0,0]
for m in modes:
    data=samples(folder,m)
    assert list(data)==['r22','q09','s34','e0','f2']
    assert all(len(seq)==9 for item in data.values() for seq in item['samples'])
    values=[x['values'][2] for x in data.values()]
    rates=[]
    for i,name in enumerate(['r22','q09','s34']):
        rate,ok=compare(data[name],data['f2'])
        counts[i]+=int(ok)
        rates.append(f'{rate:+.2%}' + ('' if ok else '†'))
    rows.append('| '+m+' | '+' | '.join(f'{x:.2f}' for x in values)+' | '+' | '.join(rates)+' |')
print('# 同批复测 · 完整调用 μs')
print()
print('版本从左到右为原版还原、上一轮精简主线、选择优化、分散采样和双热点候选。每序 9 个 A 和 9 个同版 A′ 样本，耗时列取两序 A 的中位数。末三列为 f2 对各自基线的双序平均节时。† 表示平均节时未超过 0.5%，或至少一序未超过 A/A 噪声，含退化。')
print()
print('f2 对 r22、q09、s34 分别有 '+ '、'.join(map(str,counts))+' 组达到以上条件。各分布独立报告。')
print()
print('| 组 | r22 | q09 | s34 | e0 | f2 | 对 r22 | 对 q09 | 对 s34 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
print(*rows,sep='\n')
print()
print('[原始日志](evidence/comparison/) · [分阶段、分位数及噪声](evidence/timing.csv) · [输入说明](README.md#输入字母)')
