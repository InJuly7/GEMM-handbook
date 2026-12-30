"""Measure fixed populations at several locations and two key distributions."""

import ctypes as ct
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import check_outputs as check

N = 432


def make(mode, k, seed):
    # The first 8192 scores differ from the plateau, yet round to the same half.
    x = np.full(32768, -1.0, dtype=np.float32)
    x[:8192] = np.float32(-1 + 2**-24)
    x[-1] = np.inf
    top = np.float32(-1 + 2**-12)
    step = np.float32(2**-24)
    if mode == "start":
        ix = np.arange(k)
    elif mode == "end":
        ix = np.arange(8192 - k, 8192)
    else:
        ix = np.random.default_rng(seed).permutation(8192)[:k]
    depth = (np.arange(k) * 37) % 2048 if mode != "second" else np.ones(k)
    x[ix] = top - step * depth.astype(np.float32)
    assert (x[:8192] > top - step * 2048).sum() == k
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
    for mode in ("mixed",):
        for k in (1024, 1536, 1792, 2046, 2047, 2176, 2304, 2560, 3072):
            x = np.stack([make(mode, k, 20261230 + r) for r in range(N)])
            assert check.overflow_rows([x[0]])["default"] == {0}
            f = check.fixture(x, False, {"default": set(range(N))})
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

            def predict(groups, level):
                center = (2 * np.arange(groups) + 1) * 8196 // (2 * groups)
                if groups == 4:
                    center = (2 * np.arange(4) + 1) * (8196 // 8)
                base = (center + pad[:, None]) // 4 * 4 - pad[:, None]
                ix = base[:, :, None] + np.arange(256 // groups)
                assert ix.min() >= 0 and ix.max() < 8192
                hits = (
                    x[np.arange(N)[:, None, None], ix] > np.float32(-1 + 2**-13)
                ).sum(axis=(1, 2))
                return int((hits * 8196 >= level * 2047).sum())

            print(
                "checked",
                mode,
                k,
                predict(4, 128),
                predict(16, 128),
                predict(16, 256),
                predict(16, 224),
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
