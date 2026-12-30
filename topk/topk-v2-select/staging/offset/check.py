"""Mix prefix, suffix, shifted runs, sparse and split rows in one guarded allocation."""

import ctypes as ct
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import check_outputs as ck

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
N = 288
rows = []
rng = np.random.default_rng(77361)
for i in range(N):
    n = [65537, 131071, 131072, 131073, 196621, 262151][i % 6]
    x = np.full(n, -1, np.float32)
    t = i // 6
    if t % 8 == 0:
        x[rng.choice(n, 2048, replace=False)] = 1
    elif t % 8 == 1:
        x[-2048:] = 1
    elif t % 8 == 2:
        x[:8192] = -1 + np.arange(8192, dtype=np.float32) % 3073 * 2**-24
        x[-1] = np.inf
    else:
        start = min(131072 - (i % 32) - 880, n - 2048) if t % 8 == 3 else i % 127
        x[start : start + 2048] = 1
    rows.append(x)
inputs, p, _, q, want, *_ = ck.fixture(rows, False, {"default": set()})
for name in ["cq1", "g38", "g39", "g40", "cq3", "ck5", "g41", "g42"]:
    lib = Path(name + ".so")
    fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    for pitch in [2048, 2080, 2112] if name in ["g41", "g42"] else [2048]:
        p.k = pitch
        buf = torch.empty(N * pitch + 128, device="cuda", dtype=torch.int32)
        for shift in [0, 1, 2, 3, 4, 8, 15, 16, 31]:
            buf.fill_(ck.SENTINEL)
            off = 64 + shift
            p.output = buf[off:].data_ptr()
            assert p.output % 128 == shift * 4
            for capacity in [72, 31]:
                q.fill_(ck.SENTINEL)
                assert fn(p, N, capacity, 0) == capacity
                got = buf.cpu().numpy()
                view = got[off : off + N * pitch].reshape(N, pitch)
                assert np.array_equal(view[:, :2048], want), (
                    name,
                    pitch,
                    shift,
                    capacity,
                )
                assert all(
                    np.all(b == ck.SENTINEL)
                    for b in [got[:off], got[off + N * pitch :], view[:, 2048:]]
                )
                src = q.cpu().numpy()
                used = min(36, capacity)
                ids = set(src[17 : 17 + used])
                assert (
                    src[16] == 36
                    and len(ids) == used
                    and ids <= set(np.flatnonzero(np.arange(N) // 6 % 8 == 2))
                )
                assert np.all(src[:16] == ck.SENTINEL) and np.all(
                    src[17 + used :] == ck.SENTINEL
                )
        print(
            name,
            sha256(lib.read_bytes()).hexdigest(),
            pitch,
            18 * N * 2048,
            "ok",
            flush=True,
        )
