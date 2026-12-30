"""Check the generated harness, library identities, independent checks and schedule."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median,mean
import hashlib,sys,subprocess
root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
folder=ev/(sys.argv[1] if len(sys.argv)>1 else 'wide')
grid=folder.name.startswith("grid")
repeat=2 if grid else 4
source="tools/scale.py" if grid else "tools/sweep.py"
hashes={Path(p):h for h,p in (s.split() for s in (folder/'digests').read_text().splitlines())}
for f,h in hashes.items():
    if f.suffix=='.so':
        assert h in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+f.stem+'.sha')}
    elif f.name=='bench': continue
    else:
        assert hashlib.sha256(((folder/f.name) if f.name=='host.cu' else root/f).read_bytes()).hexdigest()==h
assert subprocess.check_output([sys.executable,'-B',source],cwd=root)==(folder/'host.cu').read_bytes()
names=[f.stem for f in hashes if f.suffix=='.so']
n=len(names)
ref=names[0]
assert n>=2 and n%2==0 and (ref in ('ay3','bg1') or ref=='bt2' and folder.name=='condwide')
def parse(width,tag,order):
    step,rows=(0,tag) if grid else (tag,144)
    lines=(folder/f'{order}-{width}-{tag}.log').read_text().splitlines()
    assert lines[0]==f'sweep width {width} spacing {step or 1}'
    assert 'BW1102 gfx938' in lines[1] and lines[1].endswith(f"mode {'J' if step else 'L'} rows {rows} stride {width+4}")
    libs=names if order=='forward' else names[::-1]
    assert [s.split()[1:4] for s in lines if s.startswith('ok ')]==[[f'./{k}.so',str(rows),str(rows*2048)] for k in libs]
    assert [s.split()[1:3] for s in lines if s.startswith('stage ')]==[[f'./{k}.so',str(t)] for t in range(9) for k in libs]
    seq=defaultdict(list)
    data=defaultdict(list)
    for s in lines:
        if not s.startswith('time '): continue
        _,lib,t,arm,v=s.split()
        key=Path(lib).stem
        seq[int(t),int(arm)].append(key)
        assert 0<float(v)
        data[key,int(arm)].append(float(v))
    assert len(seq)==2*repeat*n
    for arm in [0,1]:
        pos=Counter()
        adj=Counter()
        for t in range(repeat*n):
            row=seq[t,arm]
            assert sorted(row)==sorted(libs)
            pos.update(enumerate(row))
            adj.update(zip(row,row[1:]))
        assert len(pos)==n*n and set(pos.values())=={repeat}
        assert len(adj)==n*(n-1) and set(adj.values())=={repeat}
    return data
if grid:
    print('# 固定分数分布，分别改变行数和行长\n')
    print(f'每行前 8192 个分数分散在相邻 FP32 值之间，之后为 −1，末项正无穷。行长为宽度减行号，起点为行号模 4。每批都对全部输出、哨兵和队列做检查。正逆序各 {repeat*n} 轮，每序每库各位置和相邻有序组合均出现 {repeat} 次。\n')
    print('设备有 72 个 CU，实测每个 CU 可同时驻留两个线程块。144 行可同时驻留，145 行开始需要后续批次。这只是理论驻留上限。\n')
else:
    print('# 长度与稀疏间距扫描\n')
    print(f'每批 144 行，行长为宽度减行号，起点为行号模 4。前缀组与 L 用相同分布，间隔组与 J 相同并改变相邻变化点的距离。每个版本在两序各 {4*n} 轮里均衡轮换，每序每个位置和相邻有序组合各出现 4 次。先验证索引、边界哨兵与溢出队列。\n')
print(f'完整耗时为两序 A 样本合并中位数，单位 μs。相对 {ref} 节时为分序节时比例的均值。两序都超过最大 A/A 偏差且均值超过 0.5% 才判提速，回退对调分母另算。\n')
print(('| 宽度 | 行数 | ' if grid else '| 宽度 | 间距 | ')+' | '.join(names)+' | '+' | '.join(k+' 节时' for k in names[1:])+' |')
print('|'+'---:|'*(2*n+1))
facts={}
for w,s in ([(w,r) for w in (131072,262144,524288,819200) for r in (72,144,145,216,288,576,856)] if grid else [(w,0) for w in (65536,131072,262144,262288,524288,819200,1048576)]+[(131072,16)]+[(524288,i) for i in (16,32,64,128,256,1024)]):
    results=[parse(w,s,o) for o in ('forward','reverse')]
    val=lambda k:[median(r[k,0]) for r in results]
    noise=lambda k:max(abs(median(r[k,1])/median(r[k,0])-1) for r in results)
    facts.setdefault(w,{})[s]=[[k,median(results[0][k,0]+results[1][k,0]),*val(k),100*noise(k)] for k in names]
    text=[str(w),str(s or '前缀')]+[f'{median(sum([r[k,0] for r in results],[])):.2f}' for k in names]
    for k in names[1:]:
        gain=[1-b/a for a,b in zip(val(ref),val(k))]
        loss=[1-a/b for a,b in zip(val(ref),val(k))]
        ok=lambda v:min(v)>max(noise(ref),noise(k)) and mean(v)>.005
        text.append(f"{mean(gain):+.2%}"+(' ↑' if ok(gain) else ' ↓' if ok(loss) else ' ·'))
    print('| '+' | '.join(text)+' |')
print(f'\n[原始计时](evidence/{folder.name}/) · [驱动]({source})')

if grid and '--export' in sys.argv:
    import json
    (folder/'summary.json').write_text(json.dumps(facts,separators=(',',':'))+'\n')
