"""Cross-check the host, timing-free metadata and full output for each library."""
from pathlib import Path
import hashlib
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
base=ev/'routes'
sha=lambda b:hashlib.sha256(b).hexdigest()
build={p:h for h,p in (s.split() for s in (base/'build.sha256').read_text().splitlines())}
for path in ('tools/inspect_routes.py','src/aw1.cu'):
    assert sha((root/path).read_bytes())==build[path]
body=subprocess.check_output([sys.executable,'-B','tools/inspect_routes.py'],cwd=root)
assert sha(body)==build['routes/host.cu']
names='u3 b32 av1 aw1 av3 ax2 ay0 ay2 ay4'.split()
libs={Path(p).stem:h for h,p in (s.split() for s in (base/'libs.sha256').read_text().splitlines())}
assert list(libs)==names
for name,digest in libs.items():
    assert digest in {p.read_text().splitlines()[1].split()[0] for p in ev.glob('*/'+name+'.sha')}
print('# 选择阶段交给修复阶段的行数\n')
print('单独运行选择，把输出前四槽拷回主机，接着运行修复，再逐项校验全部 1,753,088 个索引和队列。使用原动态库，不计时。直接写为连续赢家，精确键为已有精确阈值，短修复为压缩后少于 4096 项，普通裁剪为其余压缩行。前五种路径互斥，合计为溢出行。\n')
print('短裁剪表示删去 1–2047 项，缓存范围表示正规桶普通裁剪后连同对齐填充不超过 12288 项。后两列只反映进入相应路径的条件，不能证明窗口命中。删去和剩余为所有实际裁剪行的中位数，偶数行取上中位数，无裁剪时记为 0。\n')
for m in 'CHDJIXF':
    lines=(base/(m+'.log')).read_text().splitlines()
    assert 'mode '+m+' rows 856 ' in lines[0] and len(lines)==1+2*len(names)
    print('## '+m+'\n')
    print('| 版本 | 直接写 | 精确键 | 短修复 | 普通裁剪 | 未裁剪 | 短裁剪 | 缓存范围 | 删去 | 剩余 |')
    print('|---|'+'---:|'*9)
    for n,line,check in zip(names,lines[1::2],lines[2::2]):
        tag,lib,mode,*values=line.split()
        assert tag=='route' and lib=='./'+n+'.so' and mode==m
        assert check.startswith('ok '+lib+' ') and check.split()[3]=='1753088'
        d,e,s,r,p,c,t,skip,size=map(int,values)
        assert d+e+s+r+p==int(check.split()[2])==(0 if m=='F' else 850 if m in 'CH' else 856)
        assert min(map(int,values))>=0 and c<=s+r and t<=r
        print('| '+' | '.join([n]+values)+' |')
    print()
print('[主机检查程序](tools/inspect_routes.py) · [原始记录](evidence/routes/)')
