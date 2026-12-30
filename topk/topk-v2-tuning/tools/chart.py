"""Draw to-scale profiles from KDA group medians. No event times are estimated."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
with (root/'evidence/critical.csv').open() as f:
    rows={r['version']:r for r in csv.DictReader(f)}
labels={'q09':'精简基线','s02':'热点聚合','g1':'连续段压缩','a5':'双位图','s40':'只优化选择','ay3':'短段缓存'}
colors=['#147875','#be591e']
print('''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420" role="img" aria-labelledby="name details">
<title id="name">128K 高溢出输入的关键路径</title>
<desc id="details">每个版本对应 24 组选择与修复，分段中位数使用同一时间比例尺。</desc>
<rect width="1000" height="420" rx="12" fill="#f7f8f9"/>
<g font-family="Inter, system-ui, sans-serif" fill="#203342" font-size="16">
<text x="32" y="40" font-size="22" font-weight="650">128K 高溢出 · KDA 关键路径</text>
<text x="32" y="67" fill="#455967" font-size="15">BW1102　每版 24 对 kernel　横轴为分段中位数（μs）</text>
<rect x="710" y="34" width="14" height="14" fill="#147875"/><text x="732" y="47">选择和写回</text>
<rect x="876" y="34" width="14" height="14" fill="#be591e"/><text x="898" y="47">修复</text>''')
start,scale=215,0.128
for t in range(0,4001,1000):
    x=start+t*scale
    print(f'<line x1="{x}" x2="{x}" y1="108" y2="391" stroke="#d1dae0"/><text x="{x}" y="98" text-anchor="middle" font-size="14">{t}</text>')
for x,title in zip((845,958),('选择 μs','修复 μs')):
    print(f'<text x="{x}" y="98" text-anchor="end" font-size="14">{title}</text>')
for i,(name,title) in enumerate(labels.items()):
    y=131+i*47
    r=rows[name]
    print(f'<text x="32" y="{y+6}" font-weight="650">{name}</text><text x="90" y="{y+6}">{title}</text>')
    x=start
    for k,right,color in zip(('select_us','repair_us'),(845,958),colors):
        v=float(r[k])
        print(f'<rect x="{x:.2f}" y="{y-12}" width="{scale*v:.2f}" height="24" fill="{color}"/>')
        print(f'<text text-anchor="end" x="{right}" y="{y+6}" font-family="monospace">{v:.2f}</text>')
        x+=scale*v
print('</g></svg>')
