"""Extract and verify transient repair arguments after the unmodified selection launch."""

import csv
import gzip
from pathlib import Path
import ctypes as ct
from hashlib import sha256
import numpy as np
import torch
from check_outputs import K, Params, SENTINEL

W = 131072
N = 856
versions = "ak2 b28 b31 b32 b36 b37 b38".split()


def fixture(mode):
    lengths = W - np.arange(N, dtype=np.int32)
    starts = np.arange(N, dtype=np.int32) % 4
    if mode == "C":
        starts.fill(3)
    scores = np.full((N, W + 4), np.inf, dtype=np.float32)
    ref = np.empty((N, K), np.int32)
    offsets = np.arange(N, dtype=np.int32) * 7
    i = np.arange(W, dtype=np.uint32)
    for r, (n, left) in enumerate(zip(lengths, starts)):
        x = scores[r, left : left + n]
        x.fill(-1)
        if mode == "C":
            if r >= 850:
                x[:K] = 1
            else:
                x[:8192] += (i[:8192] * 37 % 3073) * 2.0**-24
                x[-1] = np.inf
        else:
            stride = 1 if mode == "D" else 16
            u = i[:n:stride] * np.uint32(2654435761) + np.uint32(37 * r)
            x[::stride] += (u % 3073) * 2.0**-24
            x[-1] = np.inf
        kth = np.partition(x, n - K)[n - K]
        above = np.flatnonzero(x > kth)
        equal = np.flatnonzero(x == kth)
        ref[r] = np.sort(np.r_[above, equal[: K - len(above)]]) + offsets[r]
    return (scores, lengths, starts, offsets), ref


def main():
    dev = torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count == 72 and "pci_bus_id=192," in str(dev)
    print(dev)
    with gzip.open("metadata/rows.csv.gz", "wt") as stream:
        writer = csv.writer(stream)
        writer.writerow("mode version row length start hint split skip".split())
        for m in "CDJ":
            inputs, ref = fixture(m)
            tens = tuple(torch.from_numpy(a).cuda() for a in inputs)
            count = 850 if m == "C" else N
            hints = None
            for v in versions:
                lib = Path(v + ".so")
                launch = ct.CDLL(str(lib.resolve()), mode=ct.RTLD_LOCAL).launch
                launch.argtypes = [Params, ct.c_uint, ct.c_uint, ct.c_int]
                launch.restype = ct.c_uint
                out = torch.full((N, K), SENTINEL, dtype=torch.int32, device="cuda")
                q = torch.zeros(N + 1, dtype=torch.int32, device="cuda")
                p = Params(
                    *(a.data_ptr() for a in tens),
                    out.data_ptr(),
                    W + 4,
                    K,
                    W + 4,
                    q.data_ptr(),
                    0,
                )
                assert (
                    int(np.max(inputs[1] + inputs[2]))
                    <= p.width
                    == p.stride
                    == inputs[0].shape[1]
                )
                assert launch(p, N, 72, 1) == 72
                torch.cuda.synchronize()
                meta = out.cpu().numpy()[:, :4].copy()
                queue = q.cpu().numpy()
                assert queue[0] == count and len(set(queue[1:73])) == 72
                assert (
                    np.all((queue[1:73] >= 0) & (queue[1:73] < count))
                    and (queue[73:] == 0).all()
                )
                assert (meta[:count, 0] == -2).all() and (meta[count:, 0] >= 0).all()
                if hints is None:
                    hints = meta[:count, 1]
                assert np.array_equal(hints, meta[:count, 1])
                assert launch(p, N, 72, 2) == 72
                torch.cuda.synchronize()
                assert np.array_equal(out.cpu().numpy(), ref), (m, v)
                for r, (_, hint, split, skip) in enumerate(meta[:count]):
                    n, left = (a[r] for a in inputs[1:3])
                    assert 0 <= skip <= n and skip % 4 == 0
                    if skip:
                        assert (split + left) % 4 == 0 and 0 <= split <= n - skip
                        assert not np.any(
                            (ref[r] >= split + r * 7) & (ref[r] < split + skip + r * 7)
                        )
                    writer.writerow((m, v, r, n, left, hint, split, skip))
                sizes, freqs = np.unique(meta[:count, 3], return_counts=True)
                print(
                    m,
                    v,
                    sha256(lib.read_bytes()).hexdigest(),
                    count,
                    "ok",
                    dict(zip(sizes.tolist(), freqs.tolist())),
                    flush=True,
                )


if __name__ == "__main__":
    assert __debug__
    main()
