"""Alternate sparse and saturated overflow on the same GPU allocations."""

import ctypes as ct
import numpy as np
import torch
from pathlib import Path
from hashlib import sha256
import check_outputs as ck

N = 865
assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
rng = np.random.default_rng(123057)
a = []
b = []
for r in range(N):
    n = 32769 - (r % 7)
    cold = np.full(n, -1, np.float32)
    cold[:2048] = 1
    x = np.full(n, [-1.0, 0.0, np.nan, 1.0][r % 4], np.float32)
    if r % 4 == 0:
        x[:8192] += rng.integers(1, 4097, 8192) * np.float32(2**-24)
    if r % 4 == 3:
        x += rng.integers(0, 3000, n) * np.float32(2**-23)
    x[-1] = np.inf
    a.append(cold)
    b.append(x)
cold = ck.fixture(a, False, {"default": set()})
hot = ck.fixture(b, False, {"default": set(range(N))})
values, p, out, q = cold[:4]
scores = torch.empty_like(values[0])
p.scores = scores.data_ptr()
rank = rng.permutation(N)
selector = torch.as_tensor(rank, device="cuda")
counts = [0, 72, 73, 432, 865, 0, 433, 144, 145, 864, 865, 1]
for n in ["ck5", "pad1", "cp5", "pad2", "pad3", "pad4"]:
    lib = Path(n + ".so")
    fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    for shift in range(4):
        buf = torch.empty(out.numel() + shift, device="cuda", dtype=torch.int32)
        out = buf[shift:]
        p.output = out[16:].data_ptr()
        assert p.output % 16 == shift * 4 and "output" in dict(ck.Params._fields_)
        out.fill_(ck.SENTINEL)
        q.fill_(ck.SENTINEL)
        for i, count in enumerate(counts):
            torch.where((selector < count)[:, None], hot[0][0], cold[0][0], out=scores)
            assert fn(p, N, 72, 0) == 72
            got, queue = out.cpu().numpy(), q.cpu().numpy()
            for x in (got, queue):
                assert np.all(x[:16] == ck.SENTINEL) and np.all(x[-16:] == ck.SENTINEL)
            want = np.where((rank < count)[:, None], hot[4], cold[4])
            assert np.array_equal(want.ravel(), got[16:-16]), (n, i)
            used = min(count, 72)
            slots = set(queue[17 : 17 + used])
            assert (
                queue[16] == count
                and len(slots) == used
                and slots <= set(np.flatnonzero(rank < count))
            ), (n, count, queue[16])
    print(
        n,
        sha256(lib.read_bytes()).hexdigest(),
        len(counts) * 4,
        N * 2048 * len(counts) * 4,
        "ok",
        flush=True,
    )
