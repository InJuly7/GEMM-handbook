"""Compare list emission and staging with dispatch counts from the same PMC run."""
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
t={r['version']:r for r in read('timing.csv') if r['batch']=='r65' and r['mode']=='C'}
m={r['version']:r for r in read('counters.csv') if r['batch']=='p15' and r['stage']=='repair'}
p={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
r={v['library']:v for v in read('verify/resources.csv') if v['stage']=='repair'}
print('# 将按序索引集中写回\n')
print('C 的 850 个溢出行都需要写入 2048 个 int32 索引，总共 6963200 字节。原先每线程把掩码中命中的项直接写到全局，所需循环次数与位置都不同。bs3 把逻辑索引放入已读完的 LDS 掩码区，块内同步后分两轮连续写入全局。\n')
print('时间单位为 μs。完整时间来自[第 65 轮](round65.md)，阶段时间来自各自独立的 24 对 KDA 调度。计数来自同批次 p15，仅统计修复核。\n')
print('| 版本 | 完整 | 选择 | 修复 | VMEM 读 | VMEM 写 | LDS 指令 | LDS 冲突 | 估计写字节 | VGPR |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for n in ('bn1','bn4','bs0','bs1','bs2','bs3','bs4'):
    assert p[n]['pairs']=='24'
    v=m[n]
    assert abs(int(v['write_bytes_model'])-850*2048*4)<=512
    if n.startswith('bs'): assert int(v['SQ_INSTS_VMEM_WR'])==850*2048//64
    ts=[t[n]['median_us'],p[n]['select_us'],p[n]['repair_us']]
    row=[n]+[f'{float(a):.2f}' for a in ts]+[f'{int(v[k]):,}' for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT','write_bytes_model')]+[r[n]['vgpr_count']]
    print('| '+' | '.join(row)+' |')
base=m['bn4']
trial=m['bs3']
assert base['SQ_INSTS_VMEM_RD']==trial['SQ_INSTS_VMEM_RD']
print(f"""
**瓶颈与代价。** bn4 到 bs3 的 VMEM 写指令少了 {1-int(trial['SQ_INSTS_VMEM_WR'])/int(base['SQ_INSTS_VMEM_WR']):.2%}。按 64 线程波、每线程写一个 int32 计算，850 × 2048 ÷ 64 正好是 27200。读指令数量没有变化，写入量也接近。LDS 冲突增加，但修复阶段节时 {1-float(p['bs3']['repair_us'])/float(p['bn4']['repair_us']):.2%}。完整 C、H、L 过线，D 慢 0.54%。D 没有执行这段缓存写回，需另行复测。

**安全条件。** 每行保留的逻辑长度加对齐填充至多 12288，uint16 足以保存逻辑位置。严格胜出和同分前缀和已确定每个输出槽的唯一写入者。最后一次前缀和中的块屏障保证旧掩码全部读完，新增的屏障保证 2048 个索引已就绪。读回后先恢复跳过的原始区间，再加 int32 偏移。压缩距离和输出索引本身仍用 32 位。

[设备改动](patches/bn4-bs3.diff) · [分段原始数据](evidence/paths.csv) · [计数器](evidence/p15/) · [边界验证](evidence/verify/compact-r65.log) · [重复调用](evidence/verify/repeat-r65.log)
""")

print("## 6 号卡交叉复核\n")
print("独立驱动中 bs3 相对 bn4 在 C、H 节时 3.247%、3.614%。平衡轮换复测为 3.078%、2.896%，D 慢 0.339% 未过线。保持单波采样不变，改用 32 位逻辑索引的 g01 与 bs3 在 C、H 都未分出。采样窗口错开少量位置也会影响结果，见[写回对照与边界输入](../topk-v2-select/staging/README.md)。")
