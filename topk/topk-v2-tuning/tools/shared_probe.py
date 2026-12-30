"""Compare instruction deltas with the independent address pattern prediction."""
from pathlib import Path
import csv
from statistics import mean,median
from summarize import samples,ev

def read(name):
    with (ev/name).open() as f:
        yield from csv.DictReader(f)

metrics={d['version']:d for d in read('counters.csv') if d['batch']=='p8' and d['stage']=='repair'}
paths={d['version']:d for d in read('critical.csv')}
timing=samples(ev/'r48','C')
reg={r['library']:r for r in read('verify/resources.csv') if r['stage']=='repair'}
predict={'ay2':0,'ay3':16*4,'bb0':4,'bb1':16,'bb2':1,'bb3':1}
assert list(metrics)==list(predict)
print('# 每行由多少个 wave 读取取样点\n')
print('C 有 850 行进入修复，1024 线程组成 16 个 wave64。每个 wave 执行 4 次标量加载或 1 次向量加载。预测值只计取样指令，实测差值用每版修复的总 VMEM 读指令数减去 ay2，包含编译布局和分支的其他变化。\n')
print('| 版本 | 预测额外读 | 实测额外读 | 读 MiB | VM 等待 | 屏障等待 | SGPR spill | KDA 修复 μs | 完整 μs | 对 ay3 节时 |')
print('|---|'+'---:|'*9)
for n,count in predict.items():
    d=metrics[n]
    extra=int(d['SQ_INSTS_VMEM_RD'])-int(metrics['ay2']['SQ_INSTS_VMEM_RD'])
    base,trial=timing['ay3'],timing[n]
    gains=[1-median(y)/median(x) for x,y in zip(base['samples'],trial['samples'])]
    passed=mean(gains)>.005 and min(gains)>max(base['noise'],trial['noise'])
    rate=f'{mean(gains):+.2%}'+('' if passed else '†') if n!='ay3' else '—'
    vals=[n,f'{count*850:,}',f'{extra:,}',f"{int(d['read_bytes_model'])/2**20:.2f}",f"{int(d['SQ_WAIT_CNT_VM']):,}",f"{int(d['SQ_WAIT_BARRIER']):,}",reg[n]['sgpr_spill_count'],f"{float(paths[n]['repair_us']):.2f}",f"{trial['values'][2]:.2f}",rate]
    print('| '+' | '.join(vals)+' |')
print('\n† 未通过双序稳定提速判据。标量溢出为汇编元数据计数，scratch 占用在独立运行日志中单列。\n')
print('[硬件计数](evidence/p8/) · [完整计时](round48.md) · [压缩分布](residual-sample.md) · [KDA 路径](evidence/critical.csv)')
