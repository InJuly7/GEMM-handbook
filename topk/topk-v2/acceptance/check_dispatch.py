"""Use the extracted upstream tree and PYTHONPATH from tools/upstream.sh."""
import os
from pathlib import Path

import torch
from sglang.kernels.ops.attention.dsv4 import topk
from sglang.srt.layers.attention.dsa import dsa_topk_backend as backend

for flag in ("SGLANG_DSA_FUSE_TOPK", "SGLANG_NSA_FUSE_TOPK", "SGLANG_OPT_USE_TOPK_V2"):
    assert flag not in os.environ, flag
for mod in (topk, backend):
    assert Path(mod.__file__).resolve().is_relative_to(Path.cwd() / "sg")

sgl = backend.DSATopKBackend.SGL_KERNEL
print("gfx", torch.cuda.get_device_properties(0).gcnArchName)
print("fused", backend.envs.SGLANG_DSA_FUSE_TOPK.get(), "v2", sgl.should_use_topk_v2())
rows, width, k = 856, 131072, 2048
r = torch.arange(rows, device="cuda", dtype=torch.int32)
starts, offsets, lengths = torch.full_like(r, 3), r * 7, width - r
scores = torch.full((rows, width + 4), -1.0, device="cuda")
values = -1 + (torch.arange(8192) * 37 % 3073).float() * 2**-24
scores[:850, :3] = torch.inf
scores[:850, 3:8195] = values.cuda()
scores[:850].scatter_(1, (lengths[:850] + 2).long()[:, None], torch.inf)
scores[850:, 3:2051] = 1
expected = torch.arange(k, device="cuda", dtype=torch.int32).repeat(rows, 1)
expected[:850, :-1] = values.argsort(descending=True, stable=True)[:k-1].sort().values.cuda()
expected[:850, -1] = lengths[:850] - 1
expected += offsets[:, None]
queue = topk._ragged_overflow(scores.device, rows)
queue.fill_(-1)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    out = sgl.topk_transform(scores, lengths, k, backend.TopkTransformMethod.RAGGED,
                             attn_metadata=None, topk_indices_offset=offsets, row_starts=starts)
    torch.cuda.synchronize()
events = [event.name for event in prof.events()
          if event.device_type in (torch.autograd.DeviceType.CUDA, torch.autograd.DeviceType.HIP)]
for kernel in ("topk_ragged_kernel", "topk_repair_kernel"):
    matches = [name for name in events if kernel in name]
    assert len(matches) == 1, matches
    print(matches[0])
assert queue[0].item() == 850 and torch.equal(queue[1:851].sort().values, r[:850])
assert torch.equal(out, expected) and out.dtype == torch.int32
print("PASS", out.numel(), "indices,", queue[0].item(), "overflows")
