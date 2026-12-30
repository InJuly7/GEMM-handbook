"""Compare independently measured paths and dispatch counters on equal workloads."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(name):
    with (ev/name).open() as f:
        return list(csv.DictReader(f))
paths={(p['mode'],p['version']):p for p in read('paths.csv')}
metrics={(p['version'],p['stage']):p for p in read('counters.csv') if p['batch']=='p13'}
timing={(p['mode'],p['version']):p for p in read('timing.csv') if p['batch']=='assembly'}
print('# 短行选择、前缀和与探测方式的组合\n')
print('完整时间取[同批轮换](assembly-rotation.md)无 profiler 的 HIP event。KDA 对每个库独立采集 24 对选择和修复调度。阶段和跨度分别取中位数，均为 μs。修复比例按累计时间计算。只列同时有两类数据的组合。\n')
print('| 输入 | 版本 | 完整 | 选择 | 修复 | 跨度 | 修复占比 |')
print('|---|---|---:|---:|---:|---:|---:|')
for m in 'CAOLJ':
    for n in ['q09','u3','ay3','ay4','bh0','bn1','bn4','bl0']:
        if (m,n) not in paths:continue
        p=paths[m,n]
        assert int(p['pairs'])==24
        ts=[timing[m,n]['median_us']]+[p[k] for k in ('select_us','repair_us','span_us')]
        print('| '+' | '.join([m,n]+[f'{float(t):.2f}' for t in ts]+[p['repair_pct']+'%'])+' |')
print('\n## 128K 高溢出 C 的计数\n')
print('表内计数是一次调度对应的硬件事件。读取量按 TCC 请求估算，VMEM 读是波级指令数。两者的变化幅度可以不同。\n')
print('| 版本 | 阶段 | VMEM 读 | VALU | LDS | LDS 冲突 | VM 等待 | 读 MiB |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for stage,name in [('ragged','选择'),('repair','修复')]:
    for n in ['bh0','bn1','bn4','bl0','bo0','bp0','bp3']:
        v=metrics[n,stage]
        values=[f'{int(v[k]):,}' for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','SQ_WAIT_CNT_VM')]
        print('| '+' | '.join([n,name]+values+[f"{int(v['read_bytes_model'])/2**20:.2f}"])+' |')
a,b=metrics['bn1','repair'],metrics['bn4','repair']
assert int(a['SQ_INSTS_VMEM_RD'])-int(b['SQ_INSTS_VMEM_RD'])==850*(16*4-1)
print("""
- **C 的选择仍占约七成。** bh0、bn1、bn4 的选择向量读和 VALU 数量相同。bh0 到 bn1 在修复阶段减少了 LDS 指令，短行 A 的收益则来自选择。[短行对照](short.md)。
- **单波探测能省指令。** bn1 的 16 个物理波各读 4 次，bn4 仅首波读一次 float4。850 行共减少 53550 条 VMEM 读指令，TCC 估算的读字节基本不变。独立时间戳中 C 的修复下降，L 的修复接近。是否稳定提速要看[双序结果](assembly-bn4.md)和[6 号卡复核](../topk-v2-select/cross/reports/wave_analysis.md)。
- **J 的成本转移到首次扫描。** bh0 到 bl0 的选择多用约 58 μs，修复少用约 246 μs。C 上融合的额外读和计算未节省后续工作。只在已确认分布合适时考虑[专用写回](round61.md)。
- **极稀疏的长行另看逐行记录。** [间距 1024 的长行](sparse.md)中，单行走通用修复会显著改变整批耗时。常规 J 的间距为 16，不能套用这组收益。

[原始时间戳](evidence/stamps/) · [计数器](evidence/p13/) · [完整事件表](evidence/counters.csv) · [KDA 归因](tools/critical.py)
""")
