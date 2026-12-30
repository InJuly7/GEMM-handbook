"""Verify histogram and tie prefixes near DPP lane/group boundaries on the actual shared libraries."""

import ctypes as ct
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import check_outputs as check


def examples():
    rng = np.random.default_rng(1307)
    for plateau, top, step in [
        (-1.0, -1 + 2**-12, 2**-24),
        (1.0, 1 + 15.5 / 1024 - 2**-23, 2**-23),
    ]:
        for boundary in (32, 64, 128, 256, 512, 1024, 1536, 2016):
            for d in (boundary - 1, boundary):
                for k in (0, 1, 15, 16, 31, 32, 1024, 2046):
                    x = np.full(32768, plateau, np.float32)
                    x[:8192] = top - d * step
                    x[:k] = top - (d - 1) * step
                    rng.shuffle(x[:8192])
                    x[-1] = np.inf
                    assert np.all(
                        x[:8192].astype(np.float16).view(np.uint16) >> 4
                        == x[8192:8193].astype(np.float16).view(np.uint16) >> 4
                    )
                    yield x


def main():
    dev = torch.cuda.get_device_properties(0)
    assert "pci_bus_id=192," in str(dev) and dev.multi_processor_count == 72
    print(dev)
    rows = list(examples())
    n = len(rows)
    fixtures = [
        check.fixture(rows, flag, check.overflow_rows(rows)) for flag in (False, True)
    ]
    print("rows", n, "indices", n * 2 * 2048)
    baseline = []
    for v in ["ay3", "bh0", "bj2", "bn1", "e01"]:
        lib = Path(v + ".so")
        fn = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [check.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for j, fixture in enumerate(fixtures):
            assert check.check(lib, fn, 72, fixture) == n
            tensors, p, out, q, ref, _, _ = fixture
            q.zero_()
            out.fill_(check.SENTINEL)
            assert fn(p, n, 72, 1) == 72
            meta = out[16:-16].reshape(n, 2048)[:, :4].cpu().numpy().copy()
            assert (meta[:, 0] == -2).all() and (meta[:, 1] & 4095 == 2047).all()
            if v == "ay3":
                baseline.append(meta)
                np.savetxt(f"rank/meta-{j}.csv", meta, fmt="%d", delimiter=",")
            assert np.array_equal(meta, baseline[j])
            pad = tensors[2].cpu().numpy() % 4
            length = 32768 - meta[:, 3]
            assert (length >= 8192).all() and (length + pad <= 12288).all()
            assert (meta[:, 2] >= 8192).all() and (meta[:, 3] > 0).all()
            assert fn(p, n, 72, 2) == 72
            torch.cuda.synchronize()
            assert np.array_equal(out[16:-16].cpu().numpy().reshape(ref.shape), ref)
            print(
                v,
                sha256(lib.read_bytes()).hexdigest(),
                j,
                "ok",
                int(length.min()),
                int(length.max()),
                flush=True,
            )


if __name__ == "__main__":
    main()
