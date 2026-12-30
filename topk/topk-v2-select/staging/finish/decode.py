"""Check each solved header and fallback result against the full NumPy oracle."""

import ctypes as ct
import numpy as np
import torch
import check_outputs as ck
from pathlib import Path

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
for m in "xabcefg":
    r = np.fromfile(f"tail/input-{m if m != 'x' else 'e'}.bin", np.int32).reshape(
        432, -1
    )
    x = np.full((432, 32768), -1, np.float32)
    x[:, :12288] = r[:, 1:12289].view(np.float32)
    x[:, -1] = np.inf
    if m == "x":
        x[::2, :8192] = np.float32(-1 + 4095 * 2**-24)
    values, p, out, q, want, *_ = ck.fixture(x, False, {"default": set(range(432))})
    if m != "x":
        assert np.array_equal(want, r[:, 12289:])
    offsets = values[3].cpu().numpy().astype(np.int64)
    raw = torch.empty(out.numel() + 3, dtype=torch.int32, device="cuda")
    for n in "cq1 cn0 ct0 ct1 ct4 ct5 cu0 cu2 cu3".split():
        k = 8 if n.startswith(("cn", "ct")) else 0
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
            full = n.startswith("cu")
            if full:
                solved = np.flatnonzero(a[:, 0] != -2)
                assert np.array_equal(a[solved], want[solved])
            else:
                assert np.all(a[:, 0] == -2) and np.all(
                    (a[:, 1] & ~(1 << 24)) == 0x43F7FF
                )
                solved = np.flatnonzero(a[:, 1] & (1 << 24))
            if n == "cq1" or m in "efg":
                assert not len(solved)
            if m == "x" and n != "cq1":
                assert np.array_equal(solved, np.arange(0, size, 2))
            if len(solved) and not full:
                split = a[solved, 2:3]
                skip = a[solved, 3:4]
                assert np.all((split >= 0) & (split <= 32768 - skip) & (skip > 0))
                idx = a[solved, 4 : 4 + k // 2].view(np.uint16).astype(np.int64)
                assert np.all(idx < 32768 - skip)
                mapped = idx + (idx >= split) * skip + offsets[solved, None]
                assert np.array_equal(mapped, want[solved, :k]) and np.array_equal(
                    a[solved, k:], want[solved, k:]
                )
            ids = torch.as_tensor(solved, dtype=torch.long, device="cuda")
            saved = values[0][ids].clone()
            values[0][ids] = 0
            assert fn(p, size, 72, 2) == used
            assert np.array_equal(q.cpu().numpy(), queue)
            values[0][ids] = saved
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
                int(full),
                "ok",
                flush=True,
            )
