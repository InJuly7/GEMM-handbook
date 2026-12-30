"""Compare supported ranks, cost of bin coverage and post-compression probes."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
def get(name):
    with (ev/name).open() as f:
        return list(csv.DictReader(f))
time={r['version']:r for r in get('timing.csv') if r['mode']=='C' and r['batch']=='r67'}
path={r['version']:r for r in get('paths.csv') if r['mode']=='C'}
metrics={r['version']:r for r in get('counters.csv') if r['stage']=='repair' and r['batch']=='p16'}
res={r['library']:r for r in get('verify/resources.csv') if r['stage']=='repair'}
print('# 精确窗口扩大后的收益范围\n')
print('按距正规粗桶上沿的 FP32 排序键数量计，bn4 使用前 2048 个键，bu1 把 4096 个 16 位计数放进相同的 8192 字节。bu2 根据采样在相邻两个 2048 键区间中选择其一。后半区间命中时，另算同一粗桶中更大的分数个数，扣除后重新校验排名。若配额为零、无符号下溢或区间内数量不足，原始排名仍交给完整选择。\n')
print('每行压缩并补齐后不超过 12288 项。两个 16 位计数放在一个 32 位原子加中，低半字累加不可能溢入高半字。bu2 使用相同上界把区间内数量和上方数量放入一次前缀和。\n')
print('| C 版本 | 完整 μs | KDA 修复 μs | VGPR | 标量溢出 | VMEM 读 | VALU | LDS 冲突 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for n in ('bn4','br2','bu0','bu1','bu2','bu3','bu5'):
    p=path[n]
    assert p['pairs']=='24'
    row=[n,f"{float(time[n]['median_us']):.2f}",f"{float(p['repair_us']):.2f}",res[n]['vgpr_count'],res[n]['sgpr_spill_count']]
    print('| '+' | '.join(row+[f"{int(metrics[n][k]):,}" for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_LDS_BANK_CONFLICT')])+' |')
print("""
原始 C 上 bu1 与 bn4 的 VMEM 读数相同，LDS 冲突从 54400 增至 267750。bu2 避免了额外的 LDS 冲突，但 VALU 数量更高。两者的修复中位数都增加。

[改变分布后](residual-full.md)，前缀长 8192、起点 1536 的密集组从 133.31 降至 101.17 μs，起点 2048 从 122.43 降至 101.07 μs。起点 4096 时未分出。前缀长 6144、起点 1023 的组中 bu1 节时 16.83%，[bu2](residual-window.md) 却慢 2.14%。这组分数在第一个区间内的期望命中数接近第 K 名，采样结果无法保证实际排名落在哪一侧。

[第 67 轮](round67.md) · [同批修复计数](evidence/p16/) · [分段时间](evidence/paths.csv)
""")
