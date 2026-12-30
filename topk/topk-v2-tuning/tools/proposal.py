"""Predict exact acceptance on hashed fixtures, independently of GPU timestamps."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import numpy as np
ev=Path(__file__).resolve().parents[1]/'evidence'
hot=ev/'hot'
expected={p:h for h,p in (line.split() for line in (hot/'compare.sha').read_text().splitlines())}
def candidates(m):
    low=m in 'lm'
    lines=(hot/'results'/('lower.txt' if low else 'records.txt')).read_text().splitlines()
    rows=[s.split() for s in lines if s.startswith(m+' ')]
    assert len(rows)==432
    digest=sha256()
    for _,r,k,reference in rows:
        r,k=int(r),int(k)
        rem=r%4
        d=np.full(32768,4096,np.int32)
        d[:8192]=4098 if low else 4095
        j=np.random.default_rng(325634+r).permutation(8192)[:k]
        d[j]=(np.arange(k)*37)%2048
        d[-1]=-1
        prefix=(-1+(4096-d[:8192])*2.**-24).astype(np.float32)
        best=np.sort(np.argsort(d,kind='stable')[:2048]).astype(np.int32)
        if r%2==0:best+=2**31-32768
        rec=np.int32(r).tobytes()+prefix.tobytes()+best.tobytes()
        assert sha256(rec).hexdigest()==reference
        digest.update(rec)
        # All other scores in these fixtures are the exact -1 plateau.
        # Compression retains K extra positions after a lower mismatch.
        last_low=np.flatnonzero(d[:8192]>4096)
        bound=max(8192,int(last_low[-1])+2049 if len(last_low) else 0)
        split=((rem+bound+3)&~3)-rem
        end=((rem+32767)&~3)-rem
        residual=np.r_[d[:split],d[end:]]
        n=len(residual)
        lanes=np.arange(64)
        pivot=(2*(lanes//16)+1)*(n//8)
        first=((pivot+rem)&~3)-rem+4*(lanes%16)
        probes=residual[first[:,None]+np.arange(4)]
        coverage=int(np.count_nonzero(probes<2048))
        match=(probes[:,0]>=2048)&(probes[:,0]==probes[:,1])
        options=probes[match,0]
        assert k==np.count_nonzero((residual>=0)&(residual<2048))
        for gate in (0,288,248):
            if len(options)<8 or gate and coverage*n>gate*2047:
                yield gate,'skip','skip'
                continue
            def judge(t):
                higher=int(np.count_nonzero(residual<t))
                equal=int(np.count_nonzero(residual==t))
                return 'exact' if higher<=2048<=higher+equal else 'too_many' if higher>2048 else 'too_few'
            yield gate,judge(options[0]),judge(min(options[0],4096))
    assert digest.hexdigest()==expected['input-'+m+'.bin']
if __name__=='__main__':
    print('# 直接输出的候选命中与回退预测\n')
    print('按记录重建各行，以独立稳定排序生成参考结果，再与 6 个输入文件及 2592 个行记录的 SHA256 对照。表中数据来自 CPU 复算。各行 32768 项，包含一个末尾正无穷。四处探测共 256 项，候选是否可用由完整压缩行的排名判定。\n')
    print('选取的重复分数若使严格更高项超过 2048，或加上并列仍不足 2048，就需重新读取。最后一列模拟将候选下限设为被裁剪的长平台值，仍需同样的完整排名判定。\n')
    print('| 输入 | 版本 | 未尝试 | 可直接输出 | 高于候选过多 | 同分仍不足 | 加下限后可直接输出 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for m in 'abeflm':
        events=list(candidates(m))
        for i,gate in enumerate((0,288,248)):
            counts=Counter(x for g,x,y in events if g==gate)
            assert sum(counts.values())==432
            limited=sum(g==gate and y=='exact' for g,x,y in events)
            print(f"| {m} | cm{i}、cm{i+3} | "+' | '.join(str(counts[n]) for n in ('skip','exact','too_many','too_few'))+f' | {limited} |')
    print('\n[输入摘要](evidence/hot/compare.sha) · [复算代码](tools/proposal.py)')
