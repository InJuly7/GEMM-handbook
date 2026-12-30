"""Check compressed length plus pad and the split repair output directly."""

import numpy as np
import torch
import ctypes as ct
import check_outputs as ck
from pathlib import Path

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
N = 432
for mode in "abcdefgh":
    rows = np.fromfile("tail/input-" + mode + ".bin", np.int32).reshape(N, -1)
    x = np.full((N, 32768), -1, np.float32)
    x[:, :12288] = rows[:, 1:12289].view(np.float32)
    x[:, -1] = np.inf
    data = ck.fixture(x, False, {"default": set(range(N))})
    assert np.array_equal(data[4], rows[:, 12289:])
    inputs, p, out, q, want = data[:5]
    for name in ["bs3", "cc3", "ci0", "ck3", "ck5", "g24"]:
        fn = ct.CDLL(str(Path(name + ".so").resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        q.fill_(ck.SENTINEL)
        q[16] = 0
        out.fill_(ck.SENTINEL)
        assert fn(p, N, 72, 1) == 72
        view = out[16:-16].reshape(N, 2048)
        flags, hints, split, skip = view[:, :4].cpu().numpy().T
        length = 32768 - skip + np.arange(N) % 4
        assert np.all(flags == -2) and np.all(hints == 0x43F7FF)
        assert int(q[16]) == N and len(set(q[17:89].cpu().numpy())) == 72
        assert fn(p, N, 72, 2) == 72
        assert np.array_equal(view.cpu().numpy(), want)
        assert torch.all(out[:16] == ck.SENTINEL) and torch.all(
            out[-16:] == ck.SENTINEL
        )
        print(
            mode,
            name,
            int(length.min()),
            int(length.max()),
            int((length <= 8192).sum()),
            int((length <= 12288).sum()),
            N * 2048,
            flush=True,
        )
