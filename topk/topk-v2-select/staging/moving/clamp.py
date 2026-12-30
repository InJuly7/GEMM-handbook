"""Force a moved window with an overloaded first counter, on both signs."""

from pathlib import Path
import ctypes as ct
import numpy as np
import torch
import check_outputs as ck

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
ops = {}
for n in "cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5".split():
    fn = ct.CDLL(str(Path(n + ".so").resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    ops[n] = fn
N = 192
L = 32768


def metadata(rows):
    f = ck.fixture(rows, False, {"default": set(range(N))})
    inputs, p, out, q = f[:4]
    q.fill_(ck.SENTINEL)
    q[16] = 0
    assert ops["cq1"](p, N, 72, 1) == 72
    a = out[16:-16].cpu().numpy().reshape(N, -1)
    assert int(q[16]) == N and np.all(a[:, 0] == -2) and np.all(a[:, 1] % 4096 == 2047)
    return a[:, 2:4].copy(), f


for sign, code in ((-1, 0xBC00), (1, 0x3C0F)):
    pair = np.array([code, code + sign], np.uint16).view(np.float16).astype(np.float32)
    edge = (pair[0] + pair[1]) * np.float32(0.5)
    if sign == 1:
        edge = np.nextafter(edge, np.float32(-np.inf))
    bits = int(edge.view(np.uint32))
    dist = np.full((N, L), 20000, np.int64)
    dist[:, :8192] = 5000 + np.arange(8192) % 1800

    def scores():
        x = (bits - sign * dist).astype(np.uint32).view(np.float32)
        x[:, -1] = np.inf
        return x

    meta, f = metadata(scores())
    del f
    for i, (split, skip) in enumerate(meta):
        length = L - int(skip)
        pad = i % 4
        assert 4096 <= length <= 12288 - pad and skip > 0
        mask = np.ones(8192, bool)
        for span in (8, 16, 64):
            for j in range(span):
                pivot = (2 * j + 1) * (length // (2 * span))
                start = ((pivot + pad) & ~3) - pad
                for k in range(start, start + 256 // span):
                    pos = k + int(skip) if k >= split else k
                    if pos < 8192:
                        mask[pos] = False
        pos = np.random.default_rng(4847 + i).permutation(np.flatnonzero(mask))
        above = (2046, 2047, 2048, 3072)[i % 4]
        origin = (3072, 4096)[(i // 4) % 2]
        dist[i, pos[:above]] = np.arange(above) % 2048
        dist[i, pos[above : above + 64]] = origin
    check, f = metadata(scores())
    assert np.array_equal(meta, check)
    values, p, out, q, want = f[:5]
    for n, fn in ops.items():
        assert ck.check(Path(n + ".so"), fn, 72, f) == N
        q.fill_(ck.SENTINEL)
        q[16] = 0
        out.fill_(ck.SENTINEL)
        assert fn(p, N, 72, 1) == 72
        a = out[16:-16].cpu().numpy().reshape(N, 2048)
        solved = a[:, 0] != -2
        assert np.array_equal(a[solved], want[solved])
        if n.startswith("cx"):
            origin = 3072 if n in ["cx2", "cx5"] else 4096
            tie = np.where((np.arange(N) // 4) % 2, 4096, 3072)
            # When ties are above the chosen origin they too count as strictly higher.
            expected = (np.arange(N) % 4 < 2) & (tie >= origin)
            assert np.array_equal(solved, expected), (
                n,
                solved.reshape(-1, 8).sum(axis=0),
            )
        saved = q.cpu().numpy()
        assert fn(p, N, 72, 2) == 72
        assert np.array_equal(q.cpu().numpy(), saved)
        assert np.array_equal(out[16:-16].cpu().numpy().reshape(N, 2048), want)
        print(sign, n, *solved.reshape(-1, 8).sum(axis=0), "ok", flush=True)
