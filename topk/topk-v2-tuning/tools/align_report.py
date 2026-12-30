"""Check staging and store width against full event timing and KDA traces."""
from pathlib import Path
import csv,gzip,hashlib,re
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
t={r['version']:r for r in read('timing.csv') if r['batch']=='r68' and r['mode']=='C'}
m={r['version']:r for r in read('counters.csv') if r['batch']=='p17' and r['stage']=='repair'}
p={r['version']:r for r in read('paths.csv') if r['mode']=='C'}
r={v['library']:v for v in read('verify/resources.csv') if v['stage']=='repair'}
for n in ['bv1','bv2','bv4']:
    asm=gzip.decompress((ev/'selector'/(n+'.s.gz')).read_bytes())
    assert hashlib.sha256(asm).hexdigest()==(ev/'r68'/(n+'.sha')).read_text().splitlines()[2].split()[0]
    body=asm.split(b'.Lfunc_end0:',1)[0]
    assert b'topk_repair_kernel' in body
    stores=re.findall(rb'^\s*((?:flat|global|buffer)_store\w+)',body,re.M)
    assert set(stores)=={b'global_store_dword'}
print('# 连续写回的对照实验\n')
print('C 每行写回 2048 个 int32。时间单位为 μs。完整时间来自第 68 轮正逆序各 17 轮，选择与修复时间来自 KDA 的 24 对调度。每个版本的计数只取修复核。\n')
print('| 版本 | 主要改动 | 完整 | 选择 | 修复 | VMEM 写 | VALU | LDS 冲突 | VGPR | LDS 字节 |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for n,desc in zip(['bn4','bs3']+[f'bv{i}' for i in range(7)],
   ['直接散写','16 位逻辑索引暂存','提前读取三组分数','对齐时合并两项','提前读取并合并两项','复用边缘直方图空间','32 位逻辑索引暂存','压缩直方图计数','压缩计数并提前读']):
    assert p[n]['pairs']=='24'
    assert abs(int(m[n]['write_bytes_model'])-850*2048*4)<=512
    ts=[t[n]['median_us'],p[n]['select_us'],p[n]['repair_us']]
    values=[n,desc]+[f'{float(x):.2f}' for x in ts]
    values+=[f'{int(m[n][k]):,}' for k in ('SQ_INSTS_VMEM_WR','SQ_INSTS_VALU','SQ_LDS_BANK_CONFLICT')]
    print('| '+' | '.join(values+[r[n]['vgpr_count'],r[n]['group_segment_fixed_size']])+' |')
print("""
bv1、bv2 对 8 字节对齐的输出尝试合并两项。检查[编译器汇编](evidence/selector/)后发现两个版本的修复核都只有 global_store_dword，VMEM 写计数也没有减少。因此这轮不能判断真正的 64 位写入有无收益。每个库都针对 544 行各测试了地址模 16 等于 0、4、8、12 四种情况，共核验 4456448 个索引。缓存长度上界只约束片内的逻辑位置，最终输出始终为 32 位。

[第 68 轮](round68.md) · [bs3 复测](repeat-bs3.md) · [四种地址对齐](evidence/verify/align-r68.txt) · [计数](evidence/p17/) · [卡 6 独立测试](../topk-v2-select/staging/README.md)
""")
