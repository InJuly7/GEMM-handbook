"""Compare actual stage paths with separately collected HCU counters."""
from pathlib import Path
import csv,sys
ev=Path(__file__).resolve().parents[1]/'evidence'
tag=sys.argv[1]
names={'longout':'bn4 bs3 bo2 bw0 bw1 bw2 bw3 bw4 bw5',
       'ldsout':'bw2 cb0 cb1 cb2 cb3 cb4 cb5 cb6',
       'dppout':'bs3 bw2 bw3 cc0 cc1 cc2 cc3 cc4 cc5 cc6'}[tag].split()
paths={(r['mode'],r['version']):r for r in csv.DictReader((ev/'paths.csv').open())}
pmc={(r['mode'],r['version'],r['stage']):r for r in csv.DictReader((ev/'counters.csv').open()) if r['batch']==tag}
assert len(pmc)==4*len(names)
print('# 长行选择和修复 · '+tag+'\n')
print('每版每组用 KDA 核验 24 对调度。时长按列独立取中位数，单位 μs。硬件计数来自另外的采样，读量按 TCC 请求估算，单位 MB。\n')
for m in 'DJ':
    print('## '+m+'\n')
    print('| 库 | 总时长 | 选择 | 修复 | 选择读指令 | 修复读指令 | 修复写指令 | 修复读量 | 修复 LDS 冲突 |')
    print('|---|'+'---:|'*8)
    for n in names:
        p=paths[m,n]
        assert int(p['pairs'])==24
        a,b=pmc[m,n,'ragged'],pmc[m,n,'repair']
        print('| '+' | '.join([n]+[f'{float(p[k]):.2f}' for k in ('span_us','select_us','repair_us')]+[
            a['SQ_INSTS_VMEM_RD'],b['SQ_INSTS_VMEM_RD'],b['SQ_INSTS_VMEM_WR'],f"{int(b['read_bytes_model'])/1e6:.2f}",b['SQ_LDS_BANK_CONFLICT']])+' |')
    print()
if tag=='longout':
    print('bs3 到 bw2 的主要变化是选择时提前证明精确阈值。D 上修复少读一遍，选择多花 48.16 μs，修复省下 295.36 μs。只看连续写回，可对比 bw0 与 bw1。D 的修复写指令从 132011 减至 27392，修复耗时从 360.72 降至 355.60 μs。J 也有相同方向。\n')
    print('选择阶段的 problem.out 指向 selected 共享数组。bw1 到 bw2 仅放宽选择的标量寄存器上限，编译器报告的标量溢出从 4 到 0。实际选择耗时接近。[全程比较](round69.md) · [只改通用路径](long-general.md)\n')
if tag=='dppout':
    print('## 逐步拆分修复指令\n')
    print('| 输入 | 版本 | LDS 指令 | 向量计算指令 | LDS 等待事件 | 修复 μs |')
    print('|---|---|---:|---:|---:|---:|')
    for m in 'DJ':
        for n in ('bs3','bw3','cc0','cc1','cc2','cc3','cc5'):
            d=pmc[m,n,'repair']
            print('| '+' | '.join([m,n,d['SQ_INSTS_LDS'],d['SQ_INSTS_VALU'],d['SQ_WAIT_INST_LDS'],f"{float(paths[m,n]['repair_us']):.2f}"])+' |')
    print('\nbs3 到 bw3 只改通用修复的写回顺序。cc0 再改末段的前缀和，使用 DPP 行移位并保留第二个块屏障。cc1 去掉这个屏障，cc2 扩展到精确窗口的排名，cc3 也改通用基数排序的排名。cc5 保留原来的散写，便于检查连续写回本身的贡献。\n')
    print('cc3 每轮的前缀和仍在写入各组总数后同步。下一次覆盖组总数之前，所有线程必须先经过掩码写完、直方图初始化或目标键发布的独立屏障。单块仍是 1024 线程，32 组各 32 个通道。选择阶段保持不变。计数跨调度采集，等待事件不能直接换算为耗时。\n')
    print('[端到端回归](round75.md) · [相对 bs3 的修改](patches/bs3-cc3.diff)\n')
print('[KDA 阶段时长](evidence/paths.csv) · [硬件计数](evidence/counters.csv) · [编译资源](evidence/verify/resources.csv)')
