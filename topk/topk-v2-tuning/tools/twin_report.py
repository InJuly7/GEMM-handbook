"""Use byte-identical libraries as negative controls in the same schedule."""
from pathlib import Path
from statistics import median,mean
from summarize import samples,ev
folder=ev/'twins'
libs={f:h for h,f in (s.split() for s in (folder/'libs.sha256').read_text().splitlines())}
for i in '14':
    assert libs[f'bn{i}.so']==libs[f'twin{i}.so']==(ev/f'r60/bn{i}.sha').read_text().splitlines()[1].split()[0]
assert 'same ragged assembly region' in (ev/'verify/selector.txt').read_text()
print('# 相同二进制的轮换对照\n')
print('分别把 bn1、bn4 的同一份动态库复制成 twin1、twin4。每份单独加载，八个库正逆序各 48 轮，每个位置和有序前驱各出现六次。每项是两个方向的节时比例均值。↑ 和 ↓ 沿用两序分别超过双方 A/A 偏差且平均超过 0.5% 的判定，其余仅列估值。\n')
print('| 输入 | bn1 → 副本 | bn4 → 副本 | bn1 → bn4 | 副本 1 → 副本 4 | bh0 → bn4 | bh0 → 副本 4 |')
print('|---|---:|---:|---:|---:|---:|---:|')
for m in 'QFMSPWCHAD':
    d=samples(folder,m)
    def compare(parent,child):
        x,y=d[parent],d[child]
        assert all(len(g)==48 for z in (x,y) for g in z['samples'])
        ratios=[median(b)/median(a) for a,b in zip(x['samples'],y['samples'])]
        gains=[1-r for r in ratios]
        back=[1-1/r for r in ratios]
        passed=lambda values:min(values)>max(x['noise'],y['noise']) and mean(values)>.005
        return f'{mean(gains):+.2%}'+(' ↑' if passed(gains) else ' ↓' if passed(back) else '')
    pairs=[('bn1','twin1'),('bn4','twin4'),('bn1','bn4'),('twin1','twin4'),('bh0','bn4'),('bh0','twin4')]
    print('| '+' | '.join([m]+[compare(*pair) for pair in pairs])+' |')
print("""
bn4 与副本在 F、M 上也出现超过门槛的时间差。bh0 到 bn4 的 Q 在首轮慢 0.99%，此处为 0.28%，换用副本为 0.56%。不据此判断 Q 存在稳定的算法退步。\n\nF、M、S、P、Q、W 不产生溢出，bn1 与 bn4 的[选择核汇编区域](evidence/verify/selector.txt)字节相同。即使这些组跨过 A/A 门槛，也不能证明单波修复带来收益。相同库的副本若有差距，说明位置轮换未消除所有误差。测试不能独立区分代码地址、缓存和频率的作用。

[二进制校验](evidence/twins/libs.sha256) · [轮换核验](twins-rotation.md) · [汇编复核](tools/select_check.py) · [原始计时](evidence/twins/)
""")
