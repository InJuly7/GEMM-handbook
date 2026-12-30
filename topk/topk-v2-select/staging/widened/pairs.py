"""Check true adjacent half-word counters on both sides of the sign boundary."""

import ctypes as ct
from pathlib import Path

import check_outputs as ck
import numpy as np
import torch

assert "pci_bus_id=192," in str(torch.cuda.get_device_properties(0))
N = 432
for sign, code in ((-1, 0xBC00), (1, 0x3C0F)):
    pair = np.array([code, code + sign], np.uint16).view(np.float16).astype(np.float32)
    edge = (pair[0] + pair[1]) * np.float32(0.5)
    if sign == 1:
        edge = np.nextafter(edge, np.float32(-np.inf))
    bits = int(edge.view(np.uint32))

    def value(d):
        return np.uint32(bits - sign * d).view(np.float32)

    assert (
        np.float16(value(0)).view(np.uint16) == code
        and np.float16(value(-1)).view(np.uint16) != code
    )
    rows = []
    for i in range(N):
        d = (0, 2046, 2048, 4094, 4096, 8190)[i % 6]
        w = (8192, 12276)[(i // 36) % 2]
        high = (1, 2046, 2047, 2048, 8000, w - 1)[(i // 6) % 6]
        row = np.full(32768, value(30000), np.float32)
        row[:w] = value(d + 1)
        ids = np.random.default_rng(27483 + i).permutation(w)[:high]
        row[ids] = value(d)
        row[-1] = np.inf
        rows.append(row)
    data, p, out, q, want, *_ = ck.fixture(rows, False, {"default": set(range(N))})
    buf = torch.empty(out.numel() + 3, dtype=torch.int32, device="cuda")
    for n in "cq1 cu0 cv4 cw0 cw1 cw2 cw3 cw4 cw5".split():
        fn = ct.CDLL(str(Path(n + ".so").resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [ck.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for shift in range(4):
            buf.fill_(ck.SENTINEL)
            p.output = buf[16 + shift :].data_ptr()
            q.fill_(ck.SENTINEL)
            q[16] = 0
            assert fn(p, N, 72, 1) == 72
            view = buf[16 + shift : 16 + shift + 2048 * N].reshape(N, 2048)
            first = view.cpu().numpy()
            solved = first[:, 0] != -2
            assert np.array_equal(first[solved], want[solved])
            saved = q.cpu().numpy()
            assert saved[16] == N and len(set(saved[17:89]) & set(range(N))) == 72
            assert np.all(saved[:16] == ck.SENTINEL) and np.all(
                saved[89:] == ck.SENTINEL
            )
            assert fn(p, N, 72, 2) == 72
            assert np.array_equal(view.cpu().numpy(), want)
            assert np.array_equal(saved, q.cpu().numpy())
            assert torch.all(buf[: 16 + shift] == ck.SENTINEL) and torch.all(
                buf[16 + shift + 2048 * N :] == ck.SENTINEL
            )
            print(sign, n, shift, *solved.reshape(-1, 6).sum(axis=0), "ok", flush=True)
