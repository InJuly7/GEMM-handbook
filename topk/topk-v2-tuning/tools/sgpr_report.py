"""Compare declared scalar budgets to allocation granules in actual dispatches."""
import csv,re
from pathlib import Path
ev=Path(__file__).resolve().parents[1]/'evidence'
def read(file):
    with (ev/file).open() as f:
        return list(csv.DictReader(f))
times={(r['mode'],r['version']):r for r in read('timing.csv') if r['batch']=='r62'}
paths={(r['mode'],r['version']):r for r in read('paths.csv')}
res={r['library']:r for r in read('verify/resources.csv') if r['stage']=='ragged'}
metrics={r['version']:r for r in read('counters.csv') if r['stage']=='ragged' and r['batch'] in ('p13','p14')}
raw={}
for batch in ['p13','p14']:
    root=ev/batch/'waits'
    names=re.findall(r'^ok ./([a-z0-9]+)\.so ',(root/'run.log').read_text(),re.M)
    data=read(root/'out.csv')[::2]
    assert len(data)==len(names)
    raw.update(zip(names,data))
names=['bl0','bp0','bp1','bp2','bo0','bp3','bp4','bp5']
print('# 选择阶段的 SGPR 上限\n')
print('同一行的三个完整时间来自第 62 轮无 profiler 计时，单位 μs。每四行共享同一套算法，只有选择核的 SGPR 上限发生变化。静态数量来自编译器元数据，调度分配数来自 rocprof 的 sgpr 字段。\n')
print('| 版本 | 上限 | 静态 | SGPR 溢出 | 调度分配 | VGPR | C | F | J |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for n,limit in zip(names,[80,84,88,96]*2):
    v=res[n]
    x=raw[n]
    assert x['scr']==v['private_segment_fixed_size']=='0' and x['arch_vgpr']=='64'
    assert x['sgpr']==('80' if limit<=84 else '96')
    for d in ('forward','reverse'):
        line,=[s for s in (ev/'r62'/f'{d}-C.log').read_text().splitlines() if s.startswith('ok ./'+n+'.so ')]
        assert line.split()[6:9]==['27392','0','2']
    elapsed=[f"{float(times[m,n]['median_us']):.2f}" for m in 'CFJ']
    print('| '+' | '.join([n,str(limit),v['sgpr_count'],v['sgpr_spill_count'],x['sgpr'],v['vgpr_count']]+elapsed)+' |')
print('\n## 关键路径和硬件计数\n')
print('阶段中位数来自 KDA。右侧计数只列 C 的选择核。前后两组计数分批采集，不能将不同轮次的波周期和整卡周期相除来估计硬件占用。\n')
print('| 版本 | C 选择 | C 修复 | J 选择 | J 修复 | VALU | 向量读 | 波周期 | 屏障等待 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for n in ['bp0','bp1','bp3','bp4']:
    vals=[]
    for m in 'CJ':
        r=paths[m,n]
        assert r['pairs']=='24'
        vals.extend(f'{float(r[k]):.2f}' for k in ('select_us','repair_us'))
    vals.extend(f'{int(metrics[n][k]):,}' for k in 'SQ_INSTS_VALU SQ_INSTS_VMEM_RD SQ_WAVE_CYCLES SQ_WAIT_BARRIER'.split())
    print('| '+' | '.join([n]+vals)+' |')
print("""
**结论。** 上限从 84 提至 88 后，两条路线的实际分配都从 80 跨到 96。C 的选择多花约 97–98 μs，修复变化不到 1 μs。J 的选择也慢了 130–143 μs。向量读与 VALU 数量不变，波周期、屏障等待反而下降。这与并发下降相符，但静态资源查询仍然都报每 CU 两块，单靠它无法确认真实驻留数。当前保留 80 或 84 的上限。

[完整时间](round62.md) · [资源表](evidence/verify/resources.csv) · [第一批计数](evidence/p13/waits/out.csv) · [第二批计数](evidence/p14/waits/out.csv) · [KDA](evidence/paths.csv)
""")

import hashlib
folder=ev/'sgpr-waves'
if folder.exists():
    files={f:h for h,f in (line.split() for line in (folder/'manifest').read_text().splitlines())}
    assert files['tools/wave_counts.sh']==hashlib.sha256((ev.parent/'tools/wave_counts.sh').read_bytes()).hexdigest()
    assert files['bench'] in {s.split()[0] for s in (ev/'r67/env.log').read_text().splitlines() if s.endswith('  bench')}
    for n in names:
        assert files[f'./{n}.so'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
    print('## 同一次调度的并发对照\n')
    print('把选择核的 SQ_WAVE_CYCLES 除以同次调度的 GRBM_COUNT，观察每单位设备周期累计的波周期。这个比值只用于同设备同输入的相对比较，不换算为驻留块数或占用百分比。每组正逆序各采一次。\n')
    print('| 输入 | 顺序 | 版本 | SGPR 分配 | 设备周期 | 波周期 | 比值 | 相对同路线 84 上限 |')
    print('|---|---|---|---:|---:|---:|---:|---:|')
    for mode in 'CF':
        for order,label in [('forward','正序'),('reverse','逆序')]:
            stem=folder/f'{order}-{mode}'
            txt=stem.with_suffix('.log').read_text()
            assert '16 contexts collected' in txt and not re.search(r'error:|segmentation fault|failed to load|terminated by signal',txt,re.I)
            expected=850 if mode=='C' else 0
            libs=re.findall(rf'^ok ./([a-z0-9]+)\.so {expected} 1753088 ',txt,re.M)
            assert libs==(names if order=='forward' else names[::-1])
            rows=read(stem.with_suffix('.csv'))
            assert len(rows)==16
            for i,row in enumerate(rows):
                assert row['Index']==str(i) and row['gpu-id']=='6' and row['scr']=='0'
                assert row['SQ_WAVES']=='13696' and row['wgr']=='1024' and row['grd']=='876544'
                assert ('topk_repair_kernel' if i%2 else 'topk_ragged_kernel') in row['KernelName']
            table=dict(zip(libs,rows[::2]))
            ratios={n:int(v['SQ_WAVE_CYCLES'])/int(v['GRBM_COUNT']) for n,v in table.items()}
            for n,b in [('bp0','bp0'),('bp1','bp0'),('bp3','bp3'),('bp4','bp3')]:
                v=table[n]
                assert v['sgpr']==raw[n]['sgpr']
                assert all(v[k]==table[b][k] for k in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','arch_vgpr','lds'))
                diff='对照' if n==b else f'{ratios[n]/ratios[b]-1:+.2%}'
                print(f"| {mode} | {label} | {n} | {v['sgpr']} | {int(v['GRBM_COUNT']):,} | {int(v['SQ_WAVE_CYCLES']):,} | {ratios[n]:.2f} | {diff} |")
    print('\n[同次采集脚本](tools/wave_counts.sh) · [两序原始调度与摘要](evidence/sgpr-waves/)')
    print('\n上限 84 → 88，两种算法、两序均出现相同变化。每设备周期累计的波周期在 C 减少 43.75%–45.18%，F 减少 46.56%–46.78%。这进一步支持实际并发下降的解释。')
