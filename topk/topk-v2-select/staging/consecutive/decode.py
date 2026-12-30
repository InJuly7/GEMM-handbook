"""Check each solved header and fallback result against the full NumPy oracle."""

import ctypes as ct
import numpy as np
import torch
import check_outputs as ck
from pathlib import Path

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
for m in "prefix suffix mixed equal puncture".split():
    x = []
    for i in range(144):
        width = [32768, 65535, 65536, 65537, 131072, 131073][i % 6] - i // 6
        row = np.full(width, -1, np.float32)
        k = width // 2
        if m == "equal":
            row.fill(1)
        elif m == "prefix" or (m == "mixed" and i % 3 == 0):
            row[:k] = 1
        elif m == "suffix" or (m == "mixed" and i % 3 == 1):
            row[k:] = 1
        else:
            row[k:] = 1
            row[k + i % 2047] = -1
            row[i % k] = 2
        x.append(row)
    values, p, out, q, want, *_ = ck.fixture(x, False, {"default": set(range(len(x)))})

    raw = torch.empty(out.numel() + 3, dtype=torch.int32, device="cuda")
    for n in "cv4 cx3 cu0 cw4 cy0 cy1 cy2 cy3 cy4 cy5".split():
        fn = ct.CDLL(str(Path(n + ".so").resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for shift in range(4):
            for size in [144, 72, 73, 47]:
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
                fallback = a[:, 0] == -2
                if m == "suffix" and n.startswith("cy"):
                    assert len(solved) > 0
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
