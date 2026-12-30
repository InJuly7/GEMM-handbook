"""Verify shared fixtures, actual balanced order and KDA traces of hot-bin trials."""
from pathlib import Path
from statistics import median,mean
import csv,hashlib,subprocess,sys,tempfile
from collections import Counter,defaultdict
from summarize import ev,samples
root=ev.parent
case=sys.argv[1] if len(sys.argv)>1 else 'hot'
assert case in ('hot','outside','direct','scorefloor','cachedrank','fusedrank')
tag={'hot':'','outside':'o','direct':'d','scorefloor':'s','cachedrank':'k','fusedrank':'v'}[case]
group={'hot':'metrics','outside':'metrics-out','direct':'metrics-direct','scorefloor':'metrics-scorefloor','cachedrank':'metrics-cachedrank','fusedrank':'metrics-fusedrank'}[case]
work=ev/case
results=work/'results'
names=['bs3','bz2','bz4']+[f'ch{i}' for i in range(7)]
if tag:
    names=['bs3','cc3','ci0','ch1']+[('cl' if tag=='o' else 'cm')+str(i) for i in range(6)]
ref='bz2' if not tag else 'ci0'
control0='bs3'
measured='ef'
if tag=='s':
    names=['ci0','ck5','cm0','cl3']+[f'cr{i}' for i in range(6)]
    control0,ref='ck5','cm0'
    measured='eflm'
if tag=='k':
    names=['ck5','cq1','cm0','cr2']+[f'cs{i}' for i in range(6)]
    control0,ref='cq1','cr2'
    measured='eflm'
if tag=='v':
    names=['cq1','cu0','cr2','cs3']+[f'cv{i}' for i in range(6)]
    control0,ref='cq1','cu0'
    measured='eflm'
base=ev/'hot'
pinned={k:h for h,k in (r.split() for r in (base/'results/manifest').read_text().splitlines())}
manifest={k:h for h,k in (r.split() for r in (results/'manifest').read_text().splitlines())}
def check(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h,path
for n in names:
    assert manifest[n+'.so'] in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+n+'.sha')}
for name in ['idle.sh','test.sh','stamps.sh',case+'.sh']:
    check((root.parent/'topk-v2' if name in ('idle.sh','test.sh') else root)/'tools'/name,manifest['tools/'+name])
with tempfile.TemporaryDirectory() as temp:
    subprocess.run([sys.executable,'-B',str(root/'tools/hot_build.py')],cwd=temp,check=True)
    for name in ['driver.cu','balanced.cu','inputs.py','lower.py','compare.sha']:
        check(Path(temp)/'hot'/name,pinned[name])
        check(base/name,pinned[name])
    checks=[line.split()[1]+': OK' for line in (base/'compare.sha').read_text().splitlines()]
    assert len(checks)==14 and checks==(results/'input-check.txt').read_text().splitlines()
for k in ['driver','balanced']:
    assert manifest[k]==pinned[k]
for file in ['lower.txt','records.txt']:
    assert (base/'results'/file).read_bytes()==(root.parent/'topk-v2-select/staging/packed/results'/file).read_bytes()
def verify(mode,order):
    raw=(results/f'{order}-{mode}.log').read_text().splitlines()
    libs=names if order=='forward' else names[::-1]
    assert 'BW1102 gfx938' in raw[0] and raw[0].endswith(f'mode {mode} rows 432 stride 32788')
    assert [s.split()[1:4] for s in raw if s.startswith('ok ')]==[[f'./{n}.so','432','884736'] for n in libs]
    schedule=defaultdict(list)
    for s in raw:
        if s.startswith('time '):
            _,lib,t,arm,v=s.split()
            assert float(v)>0
            schedule[int(t),int(arm)].append(Path(lib).stem)
    assert len(schedule)==40
    for arm in (0,1):
        positions=Counter()
        pairs=Counter()
        for t in range(20):
            group=schedule[t,arm]
            assert sorted(group)==sorted(libs)
            positions.update(enumerate(group))
            pairs.update(zip(group,group[1:]))
        assert len(positions)==100 and len(pairs)==90 and set(positions.values())==set(pairs.values())=={2}
def records(name):
    with (ev/name).open() as f:return list(csv.DictReader(f))
paths={(r['mode'],r['version']):r for r in records('paths.csv') if r['mode'] in {tag+m for m in measured}}
pmc={(r['mode'],r['version']):r for r in records('counters.csv') if r['batch']==group and r['stage']=='repair'}
assert len(paths)==len(pmc)==len(measured)*len(names)
print('# '+{'hot':'高频键与同桶竞争','outside':'窗口外高频分数的精确排名','direct':'用并列区间直接输出','scorefloor':'候选分数与平台下限','cachedrank':'候选回退与分数复用','fusedrank':'在选择阶段核验候选'}[case]+'\n')
print('每批 432 行，每行 32768 项。复用[卡 6 输入](../topk-v2-select/staging/packed/README.md)，14 个输入文件的 SHA256 和全部行记录逐项一致。每序 20 轮，每轮两份样本，每份取 3 次调用的平均值。10 个版本在每个位置和每个有序相邻组合都出现两次。每组计时前核验 884736 个索引及队列。\n')
if tag=='o':
    print('cl0、cl1 要求两个探测值属于同一对相邻键，cl2、cl3 要求探测分数相同，cl4、cl5 还使用四项写回。偶数版本先归约，奇数版本按线程累加。仅当完整计数证实第 K 名落在候选并列区内才采用候选。\n')
elif tag=='s':
    print('cr0 给 cm0 加平台下限。cr1 把跳过无效向量的 ck5 用于直接输出。cr2 再加平台下限。cr3、cr4、cr5 依次取最后一对、首尾两对的较高值和所有匹配对的最高值。所有候选都要通过全行严格更高项数与并列数量核验。\n')
elif tag=='k':
    print('cs0、cs1、cs2 在 cq1 上使用平台下限、首尾择高、全部匹配对择高。cs3、cs4、cs5 对应保留首轮分数，候选失败后直接按原窗口统计。所有版本保持每行一个修复块。\n')
elif tag=='v':
    print('cv0 到 cv2 在窗口高分不足时复用分数核对采样候选、平台下限或首尾择高。cv3 到 cv5 先证明候选名次，失败时 cv3 重读，cv4 和 cv5 复用缓存。完成行均保留粗溢出计数并直接写回。\n')
elif tag=='d':
    print('cm0 只要求有重复候选。cm1、cm2 还用采样覆盖量限制是否尝试，cm3 到 cm5 在提前解出时使用四项写回。先比较候选并构建两组掩码。严格更高的数量不超过 K，且加上同分后不少于 K 时，可以按输入顺序直接输出。\n')
else:print('bz2 用两个相邻键共用一个 32 位计数器。ch0、ch1、ch2 分别按单点、四点选取、32 线程各自选取热点，在组内归约。ch3 只在各线程内累加，ch4 每个线程独立猜测热点。ch5 专测窗口下沿，ch6 在探测落入窗口后半段时才聚合。所有版本都精确计数。\n')
for m,title in zip('abeflm',['九种数量交错','相同行随机排列','2047 个高分','1536 个高分','2047 个高分，低分移出窗口','1536 个高分，低分移出窗口']):
    for order in ('forward','reverse'):verify(m,order)
    d=samples(results,m)
    print('## '+title+'\n')
    print('| 版本 | 完整 μs | 相对 '+control0+' | 相对 '+ref+' |'+(' KDA 选择 μs | KDA 修复 μs | 修复读指令 | 修复写指令 | LDS 冲突 | LDS 等待事件 |' if m in measured else ''))
    print('|---|'+'---:|'*(9 if m in measured else 3))
    for n in names:
        vals=[n,f"{d[n]['values'][2]:.2f}"]
        for control in [control0,ref]:
            l,r=d[control],d[n]
            noise=max(l['noise'],r['noise'])
            rate=[1-median(b)/median(a) for a,b in zip(l['samples'],r['samples'])]
            back=[1-median(a)/median(b) for a,b in zip(l['samples'],r['samples'])]
            ok=lambda v:mean(v)>.005 and min(v)>noise
            vals.append('—' if control==n else f'{mean(rate):+.2%}'+(' ↑' if ok(rate) else ' ↓' if ok(back) else ' ·'))
        if m in measured:
            p=paths[tag+m,n]
            assert p['pairs']=='24'
            vals+=[p['select_us'],p['repair_us']]+[pmc[tag+m,n][key] for key in ('SQ_INSTS_VMEM_RD','SQ_INSTS_VMEM_WR','SQ_LDS_BANK_CONFLICT','SQ_WAIT_INST_LDS')]
        print('| '+' | '.join(vals)+' |')
    print()
print('↑ 和 ↓ 分别表示正反序都超过两库 A/A 噪声且平均节时超过 0.5% 的提速与回退，· 表示未分出。低分降到平台以下会同时改变压缩范围。计数、独立 KDA 分段和完整计时分开运行。\n')
print(f'[原始结果](evidence/{case}/results/) · [独立时间戳](evidence/{case}/stamps/) · [计数器](evidence/{case}/{group}/) · [构建输入](tools/hot_build.py)')
