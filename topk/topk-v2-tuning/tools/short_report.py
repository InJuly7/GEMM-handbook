"""Validate imported code boundaries and report short-row resource deltas."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
cross=root.parent/'topk-v2-select/cross'
def split(src):
    a=src.index('struct TopKRegister :')
    b=src.index('struct TopKStreaming :',a)
    c=src.index('  __shared__ impl::MaxSmem<Register2::Smem',b)
    d=src.index('    Streaming::forward<kPDL, kExactLowIdx>',c)
    return (src[a:b],src[c:d]),(src[src.index('#include'):a],src[b:c],src[d:])
for n,parent,part in [('bk0','bh0','d01'),('bk1','bh0','d04'),('bk2','bh0','d06'),
                      ('bk3','bg1','d01'),('bk4','bg1','d04'),('bk5','bg1','d06'),
                      ('bn0','bj2','d01'),('bn1','bj2','d04'),('bn2','bj2','d06')]:
    short,rest=split((root/'src'/(n+'.cu')).read_text())
    assert short==split((cross/'src'/(part+'.cu')).read_text())[0]
    assert rest==split((root/'src'/(parent+'.cu')).read_text())[1]
def rows(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
timing={(r['batch'],r['mode'],r['version']):r for r in rows('timing.csv')}
events={(r['mode'],r['version']):r for r in rows('counters.csv') if r['batch']=='shortmetrics' and r['stage']=='ragged'}
paths={(r['mode'],r['version']):r for r in rows('paths.csv')}
print('# 短行逻辑与缓存前缀和的组合\n')
print('检查了 9 个组合版本。短行寄存器选择及其调用代码与 6 号卡的 [d01、d04、d06](../topk-v2-select/cross/reports/combination.md) 逐字节一致。除文件说明外，其余代码与各自的父版一致。\n')
print('d01 在每个 float4 内合并直接入选项，再做一次位或。d04 同时从行中央取样、复用热点桶并按寄存器容量确定掩码宽度。bk1 使用 bh0 的修复，bn1 使用 bj2 的修复。寄存器选择路径处理补齐长度不超过 16384 的行。\n')
print('## 同批完整时间与独立 KDA 阶段\n')
print('完整时间分别来自第 57 和 60 轮，单位 μs。KDA 分段用单独的时间戳记录。原始 C 使用同样的流式算法，短行逻辑并不执行。\n')
print('| 输入 | 批次 | 版本 | 完整 | 选择 | 修复 | LDS 指令 | LDS 冲突 | 向量读 |')
print('|---|---|---|---:|---:|---:|---:|---:|---:|')
for m in ('A','O','C'):
    for batch,names in [('r57',['bh0','bk0','bk1','bk2']),('r60',['bh0','bj2','bn1'])]:
        for n in names:
            t=timing[batch,m,n]
            p=paths.get((m,n))
            e=events.get((m,n))
            if m!='C':assert e
            values=[m,batch,n,f"{float(t['median_us']):.2f}"]
            values+=[f'{float(p[k]):.2f}' if p else '—' for k in ('select_us','repair_us')]
            values+=[f'{int(e[k]):,}' if e else '—' for k in ('SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','SQ_INSTS_VMEM_RD')]
            print('| '+' | '.join(values)+' |')
print('\n横线表示这批未单独采集该项。[分步测量](round57.md) · [合并测试](round60.md) · [另一张卡的归因](../topk-v2-select/cross/reports/fusion_analysis.md)')
