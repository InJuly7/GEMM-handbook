"""Rebuild the J sample and move just one spike within row zero."""

from pathlib import Path
import ctypes as ct
from hashlib import sha256
import numpy as np
import torch
import check_outputs as ck

R, W, K = 144, 524288, 2048
guard = ck.SENTINEL
props = torch.cuda.get_device_properties(0)
assert props.multi_processor_count == 72 and "pci_bus_id=192," in str(props)
print(props, flush=True)
fns = {}
for n in ("bq1", "bq4"):
    lib = Path(n + ".so")
    fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    fns[n] = fn
    print(n, sha256(lib.read_bytes()).hexdigest())
length = W - np.arange(R, dtype=np.int32)
start = np.arange(R, dtype=np.int32) % 4
off = np.arange(R, dtype=np.int32) * 7
scores = np.full((R, W + 4), np.inf, dtype=np.float32)
ref = np.empty((R, K), dtype=np.int32)
tails = []
for r, sz in enumerate(length):
    x = scores[r, start[r] : start[r] + sz]
    x.fill(-1)
    i = np.arange(0, sz, 1024, dtype=np.uint64)
    u = (i * 2654435761 + r * 37) & 0xFFFFFFFF
    x[i] = -1 + (u % 3073).astype(np.float32) * np.float32(2**-24)
    x[-1] = np.inf
    tails.append(np.flatnonzero(x[4096:] > -1) + 4096)
    ref[r] = np.sort(np.argsort(-x, kind="stable")[:K]) + off[r]
pivot = 3 * (W // 8)
assert scores[0, pivot] > -1 and (scores[0, pivot + 1 : pivot + 4] == -1).all()
beg, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
base = scores[0, :W].copy()
for shift in (0, 1, 2):
    x = scores[0, :W]
    if shift:
        spike = pivot + shift
        x[pivot], x[spike] = x[spike], x[pivot]
    assert np.flatnonzero(x != base).tolist() == (
        [pivot, pivot + shift] if shift else []
    )
    assert x[pivot + shift] == base[pivot]
    ref[0] = np.sort(np.argsort(-x, kind="stable")[:K])
    tails[0] = np.flatnonzero(x[4096:] > -1) + 4096
    args = [torch.from_numpy(v).cuda() for v in (scores, length, start, off)]
    q = torch.empty(R + 33, dtype=torch.int32, device="cuda")
    out = torch.empty(R * K + 32, dtype=torch.int32, device="cuda")
    p = ck.Params(
        *(v.data_ptr() for v in args),
        out[16:].data_ptr(),
        W + 4,
        K,
        W + 4,
        q[16:].data_ptr(),
        0,
    )
    for name, fn in fns.items():
        out.fill_(guard)
        q.fill_(guard)
        q[16] = 0
        assert fn(p, R, 72, 1) == 72
        m = out[16:-16].cpu().numpy().reshape(R, K)
        assert (m[:, 0] == -2).all()
        miss = []
        for r, tail in enumerate(tails):
            if m[r, 1] & 0x20000000:
                assert m[r, 1] < 0 and m[r, 3] == len(tail) <= 1024
                assert np.array_equal(np.sort(m[r, 4 : 4 + len(tail)]), tail)
            else:
                assert m[r, 1] >= 0 and m[r, 3] == 0
                miss.append(r)
        assert fn(p, R, 72, 2) == 72
        got = out.cpu().numpy()
        slots = q.cpu().numpy()
        assert slots[16] == R and len(set(slots[17:89])) == 72
        assert ((0 <= slots[17:89]) & (slots[17:89] < R)).all() and (
            slots[89:] == guard
        ).all()
        assert np.array_equal(got[16:-16].reshape(R, K), ref)
        for v in (got, slots):
            assert (v[:16] == guard).all() and (v[-16:] == guard).all()
        assert np.array_equal(args[0].cpu().numpy(), scores)
        print(
            "check",
            shift,
            name,
            R - len(miss),
            miss,
            R * K,
            m[0, :4].tolist(),
            flush=True,
        )
        for _ in range(5):
            fn(p, R, 72, 0)
    torch.cuda.synchronize()
    for o in range(2):
        for t in range(16):
            seq = list(fns)[:: 1 - 2 * o]
            for a in range(2):
                for name in seq:
                    beg.record()
                    for _ in range(3):
                        fns[name](p, R, 72, 0)
                    end.record()
                    end.synchronize()
                    print(
                        "time",
                        shift,
                        o,
                        t,
                        (a + t) % 2,
                        name,
                        beg.elapsed_time(end) * 1000 / 3,
                    )
    if shift:
        x[pivot], x[spike] = x[spike], x[pivot]
