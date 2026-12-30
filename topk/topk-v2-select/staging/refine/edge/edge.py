"""Place the last probe hit on either side of the aligned sampling window."""

import ctypes as ct
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import check_outputs as check

N = 432


def make(mode, k):
    # The first 8192 scores differ from the plateau, yet round to the same half.
    x = np.full(32768, -1.0, dtype=np.float32)
    x[:8192] = np.float32(-1 + 2**-24)
    x[-1] = np.inf
    high = np.float32(-1 + 2**-12)
    if mode == "old":
        edge = 1024 + 63
    elif mode == "new":
        edge = 1024 - 1
    elif mode == "both":
        edge = 1024 + 32
    else:
        edge = 1024 + 64
    pos = np.r_[np.arange(1024, 1024 + 31), edge]
    more = np.setdiff1d(
        np.arange(8192),
        np.concatenate([np.arange(i - 4, i + 68) for i in range(1024, 8192, 2048)]),
    )
    x[pos] = high
    x[more[: k - len(pos)]] = high
    assert (x == high).sum() == k
    return x


def main():
    dev = torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count == 72 and "pci_bus_id=192," in str(dev)
    print(dev, flush=True)
    funcs = {}
    for n in ("bs3", "g07", "g08", "g09", "g10", "g11"):
        p = Path(n + ".so")
        fn = ct.CDLL(str(p.resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [check.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        funcs[n] = fn
        print(n, sha256(p.read_bytes()).hexdigest())
    beg, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for mode in ("old", "new", "both", "neither"):
        for k in (2046, 3072):
            x = make(mode, k)
            assert check.overflow_rows([x])["default"] == {0}
            f = check.fixture([x] * N, False, {"default": set(range(N))})
            tensors, p, out, q, ref, _, _ = f
            start = tensors[2].cpu().numpy()
            pad = start % 4
            for n, fn in funcs.items():
                assert check.check(Path(n + ".so"), fn, 72, f) == N
                q.zero_()
                out.fill_(check.SENTINEL)
                fn(p, N, 72, 1)
                marker, hint, split, skip = (
                    out[16:-16].reshape(N, 2048)[:, :4].cpu().numpy().T
                )
                assert (marker == -2).all() and (hint == 0x43F7FF).all()
                assert (split == 8192 + (-start) % 4).all() and (skip == 24572).all()
                fn(p, N, 72, 2)
                assert np.array_equal(out[16:-16].cpu().numpy().reshape(ref.shape), ref)
            mid = (32768 - skip)[:, None] // 8 * np.array([1, 3, 5, 7])

            def count(base):
                votes = (
                    x[base[:, :, None] + np.arange(64)] == np.float32(-1 + 2**-12)
                ).sum(axis=(1, 2))
                assert set(votes) <= {31, 32}
                return int((votes * (32768 - skip) >= 128 * 2047).sum())

            print(
                "checked",
                mode,
                k,
                count(mid),
                count(mid - pad[:, None]),
                N * 2048,
                flush=True,
            )
            for o in range(2):
                names = list(funcs)[:: 1 - 2 * o]
                for n in names:
                    for _ in range(5):
                        funcs[n](p, N, 72, 0)
                torch.cuda.synchronize()
                for t in range(13):
                    for a in range(2):
                        for n in names:
                            beg.record()
                            for _ in range(3):
                                funcs[n](p, N, 72, 0)
                            end.record()
                            end.synchronize()
                            print(
                                "time",
                                mode,
                                k,
                                o,
                                t,
                                (a + t) % 2,
                                n,
                                beg.elapsed_time(end) * 1000 / 3,
                            )


if __name__ == "__main__":
    main()
