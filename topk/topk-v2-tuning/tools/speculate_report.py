"""Distinguish the fused selection and repair costs from probe changes."""
from summarize import samples,ev
import csv,sys
shared=sys.argv[1:]==['sharedrank']
batch,group=('r87','sharedrank') if shared else ('r82','speculate')
def rows(file):
    with (ev/file).open() as stream:return list(csv.DictReader(stream))
paths={(r['mode'],r['version']):r for r in rows('paths.csv')}
pmc={(r['mode'],r['version'],r['stage']):r for r in rows('counters.csv') if r['batch']==group}
if shared:
    print('# 共享修复路径与专用写回\n')
    print('co0 到 co3 在 ci0 上增加选择阶段的精确计数，通过同一段修复代码输出。co1、co2 和 co3 分别复用 cj2、cj3 和 cj1 的探测方式。co4 采用专用写回，co5 先检查裁剪长度再读取标记，co6 增加 cj2 的探测过滤。\n')
else:
    print('# 提前探测能否降低融合成本\n')
    print('bw2 在选择时尝试额外计数 2046 个键。cj0 把探测读取前移，cj1 仅由第一个 wave 提前探测，cj2 和 cj3 在采样重复时分别用相邻值和整组样本过滤。探测只控制是否尝试。\n')
for m in 'DJC':
    data=samples(ev/batch,m)
    print('## '+m+'\n')
    print('| 版本 | 完整 μs | KDA 选择 μs | KDA 修复 μs | 选择读指令 | 选择 VALU | 修复读指令 | 修复写指令 |')
    print('|---|'+'---:|'*7)
    for n in data:
        p=paths[m,n]
        assert p['pairs']=='24'
        fields=[n,f"{data[n]['values'][2]:.2f}",p['select_us'],p['repair_us']]
        for stage,keys in [('ragged',['SQ_INSTS_VMEM_RD','SQ_INSTS_VALU']),('repair',['SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR'])]:
            fields.extend(pmc[m,n,stage][k] for k in keys)
        print('| '+' | '.join(fields)+' |')
    print()
print(f'完整调用来自第 {batch[1:]} 轮正反序，KDA 取各库独立的 24 对时间戳。计数器在[独立运行](evidence/{group}/)采集。\n')

if shared:
    print('## 修复阶段计数复核\n')
    print('| 组 | 版本 | 读指令 | 向量计算 | LDS 指令 | LDS 冲突 | LDS 等待 |')
    print('|---|---|'+'---:|'*5)
    for m in 'DJ':
        for n in ('bw2','co0','co3','co4','co5'):
            r=pmc[m,n,'repair']
            print('| '+' | '.join([m,n]+[f'{int(r[k]):,}' for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','SQ_WAIT_INST_LDS')])+' |')
    print('\nco3 与 bw2 每组的读、写、LDS 指令和冲突数均相同。co3 的 LDS 等待更低，向量计算多 1,439,012 条。用相同选择逻辑比较 co0 和 co4，专用写回也消除了这部分额外计算。计数只能用于定位，无法把时间差逐项分摊。')
