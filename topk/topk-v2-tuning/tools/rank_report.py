"""Separate cache-only shift, barrier, logical warp width and counter effects."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
def table(path):
    with (ev/path).open() as f:
        return list(csv.DictReader(f))
def index(path,field,match):
    return {r[field]:r for r in table(path) if match(r)}
res=index('verify/resources.csv','library',lambda r:r['stage']=='repair')
paths=index('paths.csv','version',lambda r:r['mode']=='C')
cost=index('timing.csv','version',lambda r:r['batch']=='r56' and r['mode']=='C')
events=index('counters.csv','version',lambda r:r['batch']=='p12' and r['stage']=='repair')
print('# 缓存分支的块内前缀和\n')
print('只调整一次直方图排名和一次输出位图排名。原版先在每 32 个线程内求包含自身的前缀和，再在 LDS 交换 32 个部分和。bj1、bj2 使用 DPP 在每 16 个线程内依次移动 1、2、4、8 个位置，后一半再加前一半的总和。bj3、bj4 先合成 64 线程总和再交换。\n')
print('bj0、bj2、bj3 省去读取部分和之后的第二个同步。第一次排名成功后有独立的块同步发布阈值。若失败，后备路径在下一次排名前也会同步。第二次排名之后直接写回并返回，每块最多负责一行。其他调用仍保留原来的两次同步。\n')
print('| 版本 | 分组 | 末尾同步 | 完整 μs | KDA 选择 | KDA 修复 | LDS 指令 | LGKM 等待 | 屏障等待 | SGPR spill | VGPR |')
print('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for n in ('bh0','bj0','bj1','bj2','bj3','bj4'):
    p,e,r=paths[n],events[n],res[n]
    assert p['pairs']=='24' and int(r['private_segment_fixed_size'])==0
    cells=[n,'32' if n in ('bh0','bj0') else 'DPP 64' if n in ('bj3','bj4') else 'DPP 32',
           '保留' if n in ('bh0','bj1','bj4') else '省去',f"{float(cost[n]['median_us']):.2f}",
           f"{float(p['select_us']):.2f}",f"{float(p['repair_us']):.2f}"]
    cells+=[f'{int(e[k]):,}' for k in ('SQ_INSTS_LDS','SQ_WAIT_CNT_LGKM','SQ_WAIT_BARRIER')]
    print('| '+' | '.join(cells+[r['sgpr_spill_count'],r['vgpr_count']])+' |')
print("""
- 对比 bh0 和 bj0，单独省去同步没有稳定收益。比较 bj1、bj2 时，完整时间与单次 KDA 修复的排序不同，应避免把约 1 μs 的差额归给同步。
- bh0 → bj2 的 LDS 指令少 217,600，LGKM 等待下降，屏障等待反而上升。后者来自独立计数，不能按同步点数比例推断。
- 64 线程版本的标量寄存器溢出计数和向量寄存器占用更高。五个候选的私有段都为零。

[整核双序实测](round56.md) · [阶段原始值](evidence/paths.csv) · [五版各 2,097,152 个位置核对](evidence/ranks/checks.log) · [独立 CPU 对照](tools/cache_rank_test.cu) · [相对 bh0 的改动](patches/bh0-bj2.diff)
""")
