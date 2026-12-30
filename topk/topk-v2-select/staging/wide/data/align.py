"""Check both output alignments and split metadata on the original records."""

import ctypes as ct
from pathlib import Path
import numpy as np
import torch
import check_outputs as ck

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
N = 432
for m in "aefhlmuvwx":
    buf = np.fromfile(f"input-{m}.bin", dtype=np.int32).reshape(N, -1)
    if m == "v":  # Regroup only this extra check so fixture starts and offsets follow original ids.
        buf = buf[np.argsort(buf[:, 0])]
    assert np.array_equal(buf[:, 0], np.arange(N))
    x = np.full((N, 32768), -1, np.float32)
    x[:, :8192] = buf[:, 1:8193].view(np.float32)
    x[:, -1] = np.inf
    f = list(ck.fixture(x, False, {"default": set(range(N))}))
    assert np.array_equal(f[4], buf[:, 8193:])
    for name in ("bs3", "ca5", "g20", "bv0"):
        lib = Path(name + ".so")
        fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for shift in [0, 1, 2, 3]:
            f[2] = torch.empty(N * 2048 + 32 + shift, device="cuda", dtype=torch.int32)[
                shift:
            ]
            p = f[1]
            p.output = f[2][16:].data_ptr()
            assert p.output % 16 == 4 * shift
            assert ck.check(lib, fn, 72, f) == N
            f[3][16] = 0
            assert fn(p, N, 72, 1) == 72
            out = f[2][16:-16].reshape(N, 2048)
            flags, hints, split, skip = out[:, :4].cpu().numpy().T
            assert np.all(flags == -2) and np.all(hints == 0x43F7FF)
            length = 32768 - skip
            assert np.all(skip > 0) and np.all(length + np.arange(N) % 4 <= 12288)
            assert fn(p, N, 72, 2) == 72
            assert np.array_equal(out.cpu().numpy(), f[4])
            print(
                m,
                name,
                shift,
                N * 2048,
                int(length.min()),
                int(length.max()),
                flush=True,
            )
