"""Validate the actual eager JIT wrapper and isolate host-side allocation policy."""
import concurrent.futures
import os
import threading
import time
import torch
import lightop
import sglang
from sglang.kernels.ops.attention.dsv4 import topk
from sglang.srt.layers.attention.dsa import dsa_topk_backend as backend

print(torch.__version__, lightop.__file__, sglang.__file__, topk.__file__)
assert os.path.realpath(lightop.__file__).startswith(os.getcwd() + "/lightop/")
assert os.path.realpath(topk.__file__).startswith(os.getcwd() + "/sg/")
torch.cuda.set_device(0)
d = torch.device("cuda:0")
rows, width = 856, 131072
r = torch.arange(rows, dtype=torch.int32, device=d)
lengths, offsets, starts = width-r, 7*r, torch.full_like(r, 3)
scores = torch.full((rows, width+4), -1., device=d)
v = -1. + (torch.arange(8192)*37 % 3073).float() * 2**-24
scores[:850,3:8195] = v.to(d)
scores[:850,:3] = torch.inf
scores[:850].scatter_(1,(lengths[:850]+2).long()[:,None],torch.inf)
scores[850:,3:2051] = 1
want = torch.arange(2048, device=d, dtype=torch.int32).repeat(rows,1)
want[:850,:-1] = v.argsort(descending=True, stable=True)[:2047].sort().values.to(d)
want[:850,-1] = lengths[:850]-1
want += offsets[:,None]
out = torch.empty_like(want)
queue = topk._ragged_overflow(d,rows)
assert backend._hcu_ragged_topk_v2_supported(scores,lengths,2048,offsets,starts)
assert not backend._hcu_ragged_topk_v2_supported(scores,lengths,1024,offsets,starts)
print("default v2",backend.DSATopKBackend.SGL_KERNEL.should_use_topk_v2())
print("arch",backend._hcu_ragged_arch.cache_info())
barrier = threading.Barrier(2)
def check_thread(_):
    with torch.cuda.device(d):
        x = topk._ragged_overflow(d,rows)
        barrier.wait(timeout=10)
        assert x is topk._ragged_overflow(d,rows)
        return x
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    copies = list(pool.map(check_thread,range(2)))
assert len({x.data_ptr() for x in copies+[queue]}) == 3
a = topk._ragged_overflow(d,524288)
assert a.data_ptr()!=topk._ragged_overflow(d,524288).data_ptr()
print("distinct thread queues and uncached large allocation OK")
def call(prealloc):
    return topk.topk_transform_ragged_hcu(scores,lengths,row_starts=starts,out_offsets=offsets,
                                        out=out if prealloc else None)
for prealloc in (True,False):
    for _ in range(5):
        actual=call(prealloc)
        assert torch.equal(actual,want) and queue[0].item()==850
        if prealloc:
            assert actual is out
    assert torch.equal(queue[1:851].sort().values,r[:850])
    for i in range(21):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        t=time.perf_counter_ns()
        for _ in range(3):
            actual=call(prealloc)
        host=(time.perf_counter_ns()-t)/3000
        b.record()
        b.synchronize()
        assert torch.equal(actual,want)
        print("jit",int(prealloc),i,a.elapsed_time(b)*1000/3,host)
print("PASS",want.numel())
