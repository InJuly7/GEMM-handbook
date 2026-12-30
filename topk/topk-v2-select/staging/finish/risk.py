"""Use the card-4 residual generator with an independent rotating timer and oracle."""

import ctypes as ct
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
import check_outputs as ck


# Source: topk-v2-tuning/tools/residual.py, inputs()
def inputs(count):
    rng = np.random.default_rng(65039)
    width, gap, kind = setting
    for r in range(count):
        n = 65536 - r
        half = (0xBC00, 0xC010, 0xADB0, 0x3C0F, 0x440F, 0x250F)[r % 6]
        direction = -1 if half >= 0x8000 else 1
        pair = (
            np.array([half, half + direction], np.uint16)
            .view(np.float16)
            .astype(np.float32)
        )
        edge = (pair[0] + pair[1]) * np.float32(0.5)
        if direction > 0:
            edge = np.nextafter(edge, np.float32(-np.inf))
        base = int(edge.view(np.uint32))
        row = np.full(n, np.uint32(base - direction * 8192), np.uint32)
        d = rng.integers(gap, gap + 3073, width, dtype=np.int32)
        if kind == "ties":
            d[np.arange(width) % 16 != 0] = gap + 1023
        elif kind == "decoy":
            # Only the four regions around the probe positions are near.
            d[:] += 4096
            for j in range(4):
                start = (2 * j + 1) * (width // 8)
                d[start - 32 : start + 96] = rng.integers(0, 2048, 128)
        row[:width] = (base - direction * d.astype(np.int64)).astype(np.uint32)
        x = row.view(np.float32)
        x[-1] = np.inf
        yield x


device = torch.cuda.get_device_properties(0)
assert "pci_bus_id=192," in str(device) and device.multi_processor_count == 72
ops = {}
for name in "cq1 cn0 ct0 ct1 ct4 ct5 cu0 cu2 cu3".split():
    path = Path(name + ".so")
    fn = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL).launch
    fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
    fn.restype = ct.c_uint
    ops[name] = fn
print(
    json.dumps(
        dict(
            device=str(device),
            libs={n: sha256(Path(n + ".so").read_bytes()).hexdigest() for n in ops},
        )
    ),
    flush=True,
)
N = 192
source = []
for kind, gap in [
    ("dense", 1023),
    ("dense", 1536),
    ("dense", 2048),
    ("decoy", 0),
    ("ties", 0),
    ("mixed", 0),
]:
    setting = (8192, gap, kind)
    if kind == "mixed":
        rows = [source[i % 5][i] for i in range(N)]
    else:
        rows = list(inputs(N))
        source.append(rows)
    fixture = ck.fixture(rows, False, {"default": set(range(N))})
    data, p, out, q, want = fixture[:5]
    offsets = data[3].cpu().numpy().astype(np.int64)
    triggered = {}
    for n, fn in ops.items():
        assert ck.check(Path(n + ".so"), fn, 72, fixture) == N
        out.fill_(ck.SENTINEL)
        q.fill_(ck.SENTINEL)
        q[16] = 0
        assert fn(p, N, 72, 1) == 72
        a = out[16:-16].cpu().numpy().reshape(N, 2048)
        assert int(q[16]) == N
        if n.startswith("cu"):
            ids = np.flatnonzero(a[:, 0] != -2)
            assert np.array_equal(a[ids], want[ids])
        else:
            assert np.all(a[:, 0] == -2)
            ids = np.flatnonzero(a[:, 1] & (1 << 24))
        triggered[n] = ids.tolist()
        if len(ids) and not n.startswith("cu"):
            k = 8
            split = a[ids, 2:3]
            skip = a[ids, 3:4]
            logical = a[ids, 4 : 4 + k // 2].view(np.uint16).astype(np.int64)
            length = 65536 - ids[:, None] - skip
            assert np.all(logical < length)
            decoded = logical + (logical >= split) * skip + offsets[ids, None]
            assert np.array_equal(decoded, want[ids, :k]) and np.array_equal(
                a[ids, k:], want[ids, k:]
            )
        assert fn(p, N, 72, 2) == 72
        assert np.array_equal(out[16:-16].cpu().numpy().reshape(N, 2048), want)
    x, y, z = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    samples = []
    for order, seq in enumerate([list(ops), list(ops)[::-1]]):
        for n in seq:
            for _ in range(5):
                ops[n](p, N, 72, 0)
        torch.cuda.synchronize()
        for t in range(18):
            base = [0, 1, 8, 2, 7, 3, 6, 4, 5]
            if t >= 9:
                base = base[::-1]
            for arm in range(2):
                for j in base:
                    n = seq[(j + t) % 9]
                    fn = ops[n]
                    x.record()
                    for _ in range(3):
                        fn(p, N, 72, 0)
                    z.record()
                    z.synchronize()
                    samples.append(
                        [order, t, (t + arm) % 2, n, x.elapsed_time(z) * 1000 / 3]
                    )
    phases = []
    for _ in range(9):
        for n, fn in ops.items():
            q[16] = 0
            x.record()
            fn(p, N, 72, 1)
            y.record()
            fn(p, N, 72, 2)
            z.record()
            z.synchronize()
            phases.append([n, x.elapsed_time(y) * 1000, y.elapsed_time(z) * 1000])
    for n, fn in ops.items():
        assert ck.check(Path(n + ".so"), fn, 72, fixture) == N
    print(
        json.dumps(
            dict(
                setting=setting,
                hash=sha256(b"".join(x.tobytes() for x in rows)).hexdigest(),
                solved=triggered,
                samples=samples,
                stages=phases,
                checked=True,
            )
        ),
        flush=True,
    )
