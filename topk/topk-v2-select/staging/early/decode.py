"""Check each solved header and fallback result against the full NumPy oracle."""

import ctypes as ct
import numpy as np
import torch
import check_outputs as ck
from pathlib import Path

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
for m in "abcdefgh":
    r = np.fromfile(f"tail/input-{m}.bin", np.int32).reshape(432, -1)
    x = np.full((432, 32768), -1, np.float32)
    x[:, :12288] = r[:, 1:12289].view(np.float32)
    x[:, -1] = np.inf
    values, p, out, q, want, *_ = ck.fixture(x, False, {"default": set(range(432))})
    assert np.array_equal(want, r[:, 12289:])
    offsets = values[3].cpu().numpy().astype(np.int64)
    raw = torch.empty(out.numel() + 3, dtype=torch.int32, device="cuda")
    for n, k in [
        ("cn0", 8),
        ("cn1", 128),
        ("cn3", 8),
        ("cn5", 2048),
        ("ci0", 0),
        ("cq1", 0),
        ("ck5", 0),
    ]:
        fn = ct.CDLL(str(Path(n + ".so").resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for shift, size in enumerate([432, 72, 73, 47]):
            raw.fill_(ck.SENTINEL)
            p.output = raw[16 + shift :].data_ptr()
            assert p.output % 16 == 4 * shift
            q.fill_(ck.SENTINEL)
            q[16] = 0
            used = min(72, size)
            assert fn(p, size, 72, 1) == used
            v = raw[16 + shift : 16 + shift + 2048 * size].reshape(size, 2048)
            a = v.cpu().numpy()
            queue = q.cpu().numpy()
            assert (
                queue[16] == size
                and len(set(queue[17 : 17 + used])) == used
                and set(queue[17 : 17 + used]) <= set(range(size))
            )
            assert np.all(queue[:16] == ck.SENTINEL) and np.all(
                queue[17 + used :] == ck.SENTINEL
            )
            assert np.all(a[:, 0] == -2) and np.all((a[:, 1] & ~(1 << 24)) == 0x43F7FF)
            solved = np.flatnonzero(a[:, 1] & (1 << 24))
            length = 32768 - a[:, 3] + np.arange(size) % 4
            if k == 0 or m in "defgh":
                assert not len(solved)
            if n in ["cn3", "cn5"] and m in "abc":
                assert len(solved) == size
            if len(solved):
                split = a[solved, 2:3]
                skip = a[solved, 3:4]
                assert np.all((split >= 0) & (split <= 32768 - skip) & (skip > 0))
                idx = a[solved, 4 : 4 + k // 2].view(np.uint16).astype(np.int64)
                assert np.all(idx < 32768 - skip)
                mapped = idx + (idx >= split) * skip + offsets[solved, None]
                assert np.array_equal(mapped, want[solved, :k]) and np.array_equal(
                    a[solved, k:], want[solved, k:]
                )
            assert fn(p, size, 72, 2) == used
            assert np.array_equal(v.cpu().numpy(), want[:size])
            assert torch.all(raw[: 16 + shift] == ck.SENTINEL) and torch.all(
                raw[16 + shift + 2048 * size :] == ck.SENTINEL
            )
            print(
                m,
                n,
                k,
                shift,
                size,
                len(solved),
                length.min(),
                length.max(),
                "ok",
                flush=True,
            )
