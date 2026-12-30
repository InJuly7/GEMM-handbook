"""Check each solved header and fallback result against the full NumPy oracle."""

import ctypes as ct
import numpy as np
import torch
import check_outputs as ck
from pathlib import Path

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
for m in "xyzacefg":
    r = np.fromfile(f"tail/input-{m if m not in 'xyz' else 'e'}.bin", np.int32).reshape(
        432, -1
    )
    x = np.full((432, 32768), -1, np.float32)
    x[:, :12288] = r[:, 1:12289].view(np.float32)
    x[:, -1] = np.inf
    if m == "x":
        x[::2, :8192] = np.float32(-1 + 4095 * 2**-24)
        x[1::2, :-1] = -1 + (np.arange(32767) % 3073) * 2**-24
    if m == "y":
        for i, row in enumerate(x):
            # Change whether there are 2047, 2048 or 2049 values above the candidate, counting +inf.
            width = [4096, 8192, 12276][i % 3]
            active = row[:width]
            active.fill(-1 + 2**-24)
            ngt = [2046, 2047, 2048][(i // 3) % 3]
            pos = np.random.default_rng(39181 + i).permutation(width)[:ngt]
            active[pos] = np.float32(-1 + 4095 * 2**-24)
            if (i // 9) % 2:
                active[1::13] = np.float32(-1 + 12 * 2**-24)
    if m == "z":
        for i, row in enumerate(x):
            # Adjacent radix keys sharing a packed dword; low and high halves trade predominance.
            width = 12276
            base = [2, 1024, 2046, 2048, 3070, 4094][i % 6]
            count = [1, 2046, 2047, 2048, 8192, 12275][(i // 6) % 6]
            row[:width] = -1 + (4095 - base - 1) * 2**-24
            pos = np.random.default_rng(19651 + i).permutation(width)[:count]
            row[pos] = -1 + (4095 - base) * 2**-24
    values, p, out, q, want, *_ = ck.fixture(x, False, {"default": set(range(432))})
    if m not in "xyz":
        assert np.array_equal(want, r[:, 12289:])
    raw = torch.empty(out.numel() + 3, dtype=torch.int32, device="cuda")
    for n in "cq1 cw4 cw5 cv4 cx0 cx1 cx2 cx3 cx4 cx5".split():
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
            solved = np.flatnonzero(a[:, 0] != -2)
            assert np.array_equal(a[solved], want[solved])
            if n == "cq1":
                assert len(solved) == 0
            if m == "x" and n != "cq1":
                assert np.array_equal(solved, np.arange(0, size, 2))
            fallback = a[:, 0] == -2
            assert np.all(a[fallback, 1] == 0x43F7FF)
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
                shift,
                size,
                len(solved),
                np.packbits(~fallback).tobytes().hex(),
                "ok",
                flush=True,
            )
