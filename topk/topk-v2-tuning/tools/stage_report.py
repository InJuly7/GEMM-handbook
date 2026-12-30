"""Inspect repair counters and code generation without comparing cross-batch events."""
import csv,sys,gzip,hashlib,re
from summarize import samples,ev
def read(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
num=int(sys.argv[1])
round=f'r{num}'
tag=f'p{num-56}' if num<=81 else f'p{num-58}' if num>=88 else f'p{num-57}'
names={77:'结果索引的 LDS 布局',78:'相隔 2048 个键的计数',79:'打包计数和向量写回',80:'重复键的局部累加',81:'通用前缀和与提前读取',83:'跳过无效向量',84:'验证窗口外的高频分数',85:'直接按并列区间写出',88:'掩码尾部的共享内存访问',90:'以平台值校正候选',91:'一行一块与候选回退时保留缓存'}
p={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
r={v['library']:v for v in read('verify/resources.csv') if v['stage']=='repair'}
m={v['version']:v for v in read('counters.csv') if v['batch']==tag and v['stage']=='repair'}
t=samples(ev/round,'C')
assert set(t)-set(m) in (set(),{'bn4'})
print('# '+names[num]+'\n')
print('C 组完整时间取两序合并中位数，KDA 修复时间取 24 对独立时间戳。寄存器与私有段来自编译器元数据，LDS 冲突和等待是独立采集的硬件计数。\n')
print('| 版本 | 完整 μs | 修复 μs | VGPR | SGPR 溢出 | 私有段 B | 向量计算 | 读指令 | 写指令 | LDS 冲突 | LDS 等待 |')
print('|---|'+'---:|'*10)
for n in m:
    assert p[n]['pairs']=='24'
    fields=[n,f"{t[n]['values'][2]:.2f}",f"{float(p[n]['repair_us']):.2f}"]
    fields+=[r[n][k] for k in ('vgpr_count','sgpr_spill_count','private_segment_fixed_size')]
    fields+=[m[n][k] for k in ('SQ_INSTS_VALU','SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_LDS_BANK_CONFLICT','SQ_WAIT_INST_LDS')]
    print('| '+' | '.join(fields)+' |')
print()
if num in (79,81):
    print('## 实际写回宽度\n')
    print('只统计新版本。对照已归档汇编的 SHA256。C 输入对齐，850 个修复块各写 2048 项。预测值按 64 个通道每次各写指定数量的索引来算。未对齐的路径保留单项写。\n')
    print('| 版本 | 向量路径 | 预测写指令 | 实测写指令 |')
    print('|---|---|---:|---:|')
    widths=(2,4,2,4,4,2,4) if num==79 else (1,2,4,4,4,4)
    for i,width in enumerate(widths):
        n=('cg' if num==79 else 'ci')+str(i)
        asm=gzip.decompress((ev/'selector'/(n+'.s.gz')).read_bytes())
        assert hashlib.sha256(asm).hexdigest()==r[n]['isa_sha256']
        body=asm.split(b'.Lfunc_end0:',1)[0]
        assert b'topk_repair_kernel' in body
        names_in_asm={v.decode() for v in re.findall(rb'^\s*((?:flat|global|buffer|scratch)_store\w+)',body,re.M)}
        emitted=('flat' if i==4 else 'global')+'_store_dword'+('x'+str(width) if width>1 else '')
        assert names_in_asm=={'global_store_dword',emitted},(n,names_in_asm)
        print(f"| {n} | `{emitted}` | {850*2048//(64*width)} | {m[n]['SQ_INSTS_VMEM_WR']} |")
    print()
if num==77:
    print('ce0 把两个相隔 1024 项的逻辑索引放在一个 32 位字内。ce1 按位置与右移 5 位的结果做异或。ce2 复用整个掩码空间存放 32 位索引，ce3 在此基础上重排。ce4、ce5 分别在提前读取的 bv0 上应用 ce0、ce3 的布局。\n')
    print('[简化模型](tools/bank_model.py) 以 32 通道和 32 个 4 字节 bank 计算每轮同一 bank 的最大访问数。它忽略了硬件广播、掩码与原子操作。简化模型只用于挑选候选，结论依据实测。\n')
if num==78:
    print('cf0 把距上沿 d 和 d+2048 的两个计数打包，分低高半字同时做前缀和，根据前一半总数选取目标区间。每行不超过 12288 项，不会产生跨半字进位。cf1、cf2 再异或重排，cf3、cf4 只在原相邻计数上做重排。cf5、cf6 对两种布局各加一份分片，原子操作按 32 线程组交替分配到两个分片，计数相加后再求前缀和。\n')
if num==79:
    print('cg0、cg1 在 bz1 上分别写两项、四项。cg2、cg3、cg4 从 bz2 出发，分别写两项、四项和 volatile 四项。cg5、cg6 从 cf0 的双区间计数出发。所有版本在对齐不足时都回退到普通连续写。\n')
if num==81:
    print('ci0 将 cc3 的缓存读取提前，ci1、ci2 在此基础上分别写两项和四项。ci3、ci4 仅对 cc3 加入四项写回，后者使用 volatile。ci5 从 cc1 出发，提前读取并写四项。\n')
if num==83:
    print("ck0 只跳过无效向量的计数，ck1 只跳过生成掩码，ck2 同时跳过这两步和访问无效向量。ck3 再将读取提前。ck4 和 ck5 分别从 ck2、ck3 去掉第四段的空掩码，读取时将对应结果设为零。\n")
print(f'[跨输入计时](round{num}.md) · [对齐检查](evidence/verify/align-r{num}.txt) · [时间戳](evidence/paths.csv) · [计数](evidence/{tag}/)')
