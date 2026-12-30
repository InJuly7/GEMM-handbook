"""Independent phase, single-row swaps and double-spike controls."""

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
for n in ("bt0", "bt2"):
    lib = Path(n + ".so")
    fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    fns[n] = fn
    print(n, sha256(lib.read_bytes()).hexdigest())
length = W - np.arange(R, dtype=np.int32)
start = np.arange(R, dtype=np.int32) % 4
off = np.arange(R, dtype=np.int32) * 7
beg, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
pivot = 3 * (W // 8)
for shift in ("double", "last", "none", 0, 1):
    phase = shift if isinstance(shift, int) else 0
    scores = np.full((R, W + 4), np.inf, np.float32)
    ref = np.empty((R, K), np.int32)
    tails = []
    prediction = {name: [] for name in fns}
    for r, sz in enumerate(length):
        x = scores[r, start[r] : start[r] + sz]
        x.fill(-1)
        i = np.arange(phase, sz, 1024, dtype=np.uint64)
        u = (i * 2654435761 + r * 37) & 0xFFFFFFFF
        x[i] = -1 + (u % 3073).astype(np.float32) * np.float32(2**-24)
        x[-1] = np.inf
        if r == 0 and shift in ("local", "double"):
            original = x.copy()
            x[pivot], x[pivot + 1] = x[pivot + 1], x[pivot]
            moved = [pivot, pivot + 1]
            if shift == "double":
                x[pivot + 2], x[pivot + 1024] = x[pivot + 1024], x[pivot + 2]
                moved += [pivot + 2, pivot + 1024]
            assert np.flatnonzero(x != original).tolist() == moved
            assert np.array_equal(np.sort(x[moved]), np.sort(original[moved]))
        if r == 0 and shift in ("last", "none"):
            original = x.copy()
            moved = []
            for j in (1, 3, 5, 7):
                base = j * (W // 8)
                assert x[base] > -1
                for delta in (2, 4, 6):
                    if j == 7 and delta == 6 and shift == "last":
                        continue
                    a, b = base + delta, base + (8 + delta) * 1024
                    assert x[b] > -1 and x[a] == -1
                    x[a], x[b] = x[b], x[a]
                    moved.extend([a, b])
            assert np.flatnonzero(x != original).tolist() == sorted(moved)
            assert np.array_equal(np.sort(x[moved]), np.sort(original[moved]))
        tails.append(np.flatnonzero(x[4096:] > -1) + 4096)
        ref[r] = np.sort(np.argsort(-x, kind="stable")[:K]) + off[r]
        pos = 3 * (int(sz) // 8)
        a0, a1, a2, a3 = x[pos : pos + 4]
        pairs = [
            8 * g + k
            for g in range(4)
            for k in (0, 2, 4, 6)
            if x[(2 * g + 1) * (int(sz) // 8) + k]
            == x[(2 * g + 1) * (int(sz) // 8) + k + 1]
        ]
        if not pairs:
            prediction["bt2"].append(r)
        if r == 0:
            print("pairs", shift, pairs, flush=True)
        if not (a0 == a1 or a2 == a3):
            prediction["bt0"].append(r)
    print(
        "phase",
        shift,
        scores[0, pivot : pivot + 4].view(np.uint32).tolist(),
        flush=True,
    )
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
        assert miss == prediction[name], (shift, name, miss, prediction[name])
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
