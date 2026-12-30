"""Run after tools/test.sh build. Pass the compiled .so files as arguments.
Uses the C launch ABI, a separate NumPy oracle and the default HIP stream.
"""
import ctypes as ct
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

K = 2048
I32_MAX = 2**31 - 1
SENTINEL = -12345


class Params(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p) for name in ("scores", "lengths", "starts", "offsets", "output")
    ] + [
        ("stride", ct.c_int64), ("k", ct.c_uint32), ("width", ct.c_uint32),
        ("queue", ct.c_void_p), ("capacity", ct.c_uint32),
    ]


def rows():
    # Force the cutoff into each specialized tie path with shuffled winners.
    rng = np.random.default_rng(236)
    for count in (2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2048, 2049):
        for n in (8189, 16381, 16403):
            x = np.full(n, -2, np.float32)
            above = K - count // 2
            x[:above] = 1
            x[above:above+count] = rng.integers(0, 3, count) * 2.0**-23 + 0.5
            yield rng.permutation(x)
    for n in (0, 1, K - 1, K, K + 1, 8192, 8193, 16384, 16385, 32767, 32768,
              32769, 65535, 65536, 65537, 131071, 131072, 131073, 262145):
        yield rng.standard_normal(n, dtype=np.float32)
    for n in (65537, 131073, 262145):
        for value in (-np.inf, np.nan, -0., 2.0**-20, 1., -1., 65520.):
            x = np.full(n, value, np.float32)
            # Require a strict winner after the first bitmap tile.
            x[-1] = np.inf
            yield x
        x = np.resize(np.array([np.nan, -np.nan, -np.inf, np.inf, -0., 0.], np.float32), n)
        yield x
    # Half-bin boundaries in both sign directions, including the adjacent fp32 values.
    for hi in (0x410, 0x4000, 0x7bf0):
        lo, high = np.array([hi-1, hi], np.uint16).view(np.float16).astype(np.float32)
        mid = np.float32((lo + high) / 2)
        for m in (mid, -mid):
            for direction in (np.float32(-np.inf), np.float32(np.inf)):
                yield rng.permutation(np.repeat([m, np.nextafter(m, direction)], 4201))
    # More overflows than a CU-sized queue can hold. Interleave good rows.
    for i in range(160):
        x = np.zeros(4101, np.float32)
        x[-(K if i % 5 == 0 else 1):] = 3
        yield x


def overflow_rows(examples):
    """Predict the coarse bucket size at the sorted cutoff, without simulating the kernel."""
    result = {"default": set(), "x_coarse11": set(), "x_allscan": set()}
    for r, x in enumerate(examples):
        if len(x) <= K:
            continue
        result["x_allscan"].add(r)
        with np.errstate(over="ignore"):
            half = np.where(x == 0, np.float32(0), x).astype(np.float16).view(np.uint16)
        # Equality within a bin only needs the upper bits. Reserve a bin for NaNs.
        for shift, variant in [(4, "default"), (5, "x_coarse11")]:
            bins = np.where(np.isnan(x), 65535, half >> shift)
            cutoff = np.argsort(-x, kind="stable")[K-1]
            if np.count_nonzero(bins == bins[cutoff]) > K:
                result[variant].add(r)
    return result


def fixture(examples, null_starts, overflow):
    lengths = np.array([len(x) for x in examples], np.int32)
    batch = len(examples)
    starts = np.arange(batch, dtype=np.int32) % (1 if null_starts else 8)
    offsets = np.where(starts % 2, 0, I32_MAX - np.maximum(1, lengths) + 1).astype(np.int32)
    width = max(4096, int((starts + lengths).max()))
    stride = (width + 19) // 4 * 4
    scores = np.full((batch, stride), np.inf, np.float32)
    expected = np.full((batch, K), -1, np.int32)
    for r, x in enumerate(examples):
        scores[r, starts[r]:starts[r]+len(x)] = x
        # NaNs sort after -inf, equal values retain their original order.
        best = np.argsort(-x, kind="stable")[:K]
        expected[r, :len(best)] = np.sort(best) + offsets[r]
    values = [torch.from_numpy(a).cuda() for a in (scores, lengths, starts, offsets)]
    output = torch.empty(batch*K+32, device="cuda", dtype=torch.int32)
    queue = torch.empty(batch+1+32, device="cuda", dtype=torch.int32)
    p = Params(*(a.data_ptr() for a in values), output[16:].data_ptr(), stride,
               K, width, queue[16:].data_ptr(), 0)
    if null_starts:
        p.starts = None
    return values, p, output, queue, expected, scores, overflow


def check(path, fn, cu, fixture_data):
    values, p, out, q, expected, scores, overflow = fixture_data
    batch = len(expected)
    out.fill_(SENTINEL)
    q.fill_(SENTINEL)
    capacity = fn(p, batch, cu, 0)
    torch.cuda.synchronize()
    result = out.cpu().numpy()
    queue = q.cpu().numpy()
    for array in (result, queue):
        if np.any(array[:16] != SENTINEL) or np.any(array[-16:] != SENTINEL):
            raise ValueError(f"{path} guard changed")
    got = result[16:-16].reshape(expected.shape)
    if not np.array_equal(got, expected):
        r, i = np.argwhere(got != expected)[0]
        raise ValueError(f"{path} row {r}, slot {i}: {got[r,i]} != {expected[r,i]}")
    if not np.array_equal(values[0].cpu().numpy().view(np.uint32), scores.view(np.uint32)):
        raise ValueError(f"{path} input changed")
    required = overflow.get(path.stem, overflow["default"])
    if not 0 < capacity <= batch or queue[16] != len(required):
        raise ValueError(f"{path} capacity {capacity}, count {queue[16]} vs {len(required)}")
    used = min(capacity, len(required))
    seen = set(queue[17:17+used])
    if len(seen) != used or not seen <= required or np.any(queue[17+used:-16] != SENTINEL):
        raise ValueError(f"{path} invalid queue contents")
    return queue[16]


def main(paths):
    if not paths:
        raise SystemExit("pass at least one compiled shared library")
    props = torch.cuda.get_device_properties(0)
    print(props, torch.__version__, np.__version__, flush=True)
    examples = list(rows())
    # Keep the wide rows separate to bound the memory for each fixture.
    groups = [[x for x in examples if len(x) <= 16403], [x for x in examples if len(x) > 16403]]
    fixtures = []
    for group in groups:
        overflow = overflow_rows(group)
        fixtures.extend(fixture(group, null, overflow) for null in (False, True))
    print("rows", [len(f[4]) for f in fixtures], "indices per library", 2*len(examples)*K)
    for path in paths:
        lib = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL)
        fn = lib.launch
        fn.argtypes = [Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        counts = [check(path, fn, props.multi_processor_count, f) for f in fixtures]
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), "ok", *counts, flush=True)


if __name__ == "__main__":
    main([Path(s) for s in sys.argv[1:]])
