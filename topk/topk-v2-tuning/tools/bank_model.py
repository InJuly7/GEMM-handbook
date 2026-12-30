"""A relative collision model, not an architectural counter conversion."""
from collections import Counter
import sys
def lines(pad):
    vals=[i*37%3073 for i in range(8192)]
    # The last winner is +inf. Only its 16-wide group matters here.
    chosen=sorted(sorted(range(8192),key=lambda i:-vals[i])[:2047])+[8192]
    groups=Counter((i+pad)//16 for i in chosen)
    offset=0
    jobs={}
    for g,count in sorted(groups.items()):
        for j in range(count):
            jobs.setdefault((g//32,j),[]).append(offset+j)
        offset+=count
    assert offset==2048
    return jobs.values()

def methods():
    yield 'plain',lambda p:p
    yield 'half',lambda p:2*(p%1024)+p//1024
    for r in range(1,11):
        yield 'xor'+str(r),lambda p,r=r:p^(p>>r)
        yield 'full'+str(r),lambda p,r=r:2*(p^(p>>r))
        yield 'rotate'+str(r),lambda p,r=r:(p>>r)|((p<<(11-r))&2047)

def conflicts(f):
    res=[]
    for pad in range(4):
        def count(group):
            return max(Counter((f(i)//2)%32 for i in group).values())-1
        res.append(sum(count(group) for group in lines(pad)))
    rd=sum(count(range(i,i+32)) for i in range(0,2048,32))
    return res,rd

if __name__=='__main__':
    for name,f in methods():
        domain=set(map(f,range(2048)))
        assert len(domain)==2048 and min(domain)==0 and max(domain)<4096
        w,r=conflicts(f)
        print(name,*w,r,sum(w)+4*r)
