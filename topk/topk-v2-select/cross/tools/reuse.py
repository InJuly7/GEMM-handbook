"""Mix all routes and alternate a compact queue with a scan on the same buffers."""

import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from check_outputs import K, Params, SENTINEL, overflow_rows

ROWS = 160
WIDTH = 32780
COUNTS = [0, 73, 72, 1, 71, 160, 128, 0]
CYCLES = 12


def fixture(count):
    rng = np.random.default_rng(0x236 + count)
    marked = set(rng.choice(ROWS, count, replace=False))
    data = np.full((ROWS, WIDTH), np.nan, dtype=np.float32)
    starts = np.arange(ROWS, dtype=np.int32) % 8
    lengths = np.zeros(ROWS, dtype=np.int32)
    reference = np.empty((ROWS, K), dtype=np.int32)
    examples = []
    for row in range(ROWS):
        base = [2053, 8192, 8193, 16384, 16385, 32768, 32768, 32768][(row // 8) % 8]
        n = lengths[row] = base - row % 4
        x = data[row, starts[row] : starts[row] + n]
        if row in marked:
            x.fill(-1.0)
            if n > 16384 and (row // 8) % 8 == 5:
                # Candidate cut right around repair_small, with different alignments.
                x[:2800] = x[31472:] = np.float32(-1 + 2**-24)
                x[2799] = np.float32(-1 + 2**-23)
            elif n > 16384 and (row // 8) % 8 == 6:
                x[:8192] = -1.0 + ((np.arange(8192) * 37) % 3073) * 2.0**-24
                x[-1] = np.inf
            elif n > 16384 and (row // 8) % 8 == 7:
                x[n // 2 :] = 1.0
            else:
                x[-1] = np.inf
        elif row % 4 == 0:
            x.fill(-1.0)
            x[rng.choice(n, K, replace=False)] = np.inf
        elif row % 4 == 1:
            x[:] = rng.standard_normal(n, dtype=np.float32)
            x[-2:] = np.inf
        else:
            tie_size = [2, 33, 65, 129, 512, 1025, 2048][row % 7]
            strict = min(K - 1, n - tie_size)
            x.fill(-np.inf)
            x[:strict] = np.inf
            x[strict : strict + tie_size] = (
                -1.0 + rng.integers(0, 3073, tie_size) * 2.0**-24
            )
            rng.shuffle(x)
        examples.append(x)
        reference[row] = np.sort(np.argsort(-x, kind="stable")[:K])
    assert overflow_rows(examples)["default"] == marked
    return (
        tuple(torch.from_numpy(v).cuda() for v in (data, lengths, starts)),
        reference,
        marked,
    )


def run(paths):
    fixtures = {n: fixture(n) for n in sorted(set(COUNTS))}
    dev = torch.cuda.get_device_properties(0)
    cu = dev.multi_processor_count
    assert cu == 72
    assert "pci_bus_id=192," in str(dev)
    print(dev)
    print(
        "counts",
        *COUNTS,
        "cycles",
        CYCLES,
        "indices per library",
        ROWS * K * len(COUNTS) * CYCLES,
    )
    output = torch.full((ROWS * K + 32,), SENTINEL, device="cuda", dtype=torch.int32)
    queue = torch.full((ROWS + 33,), SENTINEL, device="cuda", dtype=torch.int32)
    offsets = torch.empty(ROWS, device="cuda", dtype=torch.int32)
    prior = queue.cpu().numpy().copy()
    for path in paths:
        fn = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        for i, count in enumerate(COUNTS * CYCLES):
            tensors, ref, marked = fixtures[count]
            # Any stale selected index has a disjoint numerical range.
            offset = (i + 1) * WIDTH
            offsets.fill_(offset)
            p = Params(
                *(t.data_ptr() for t in tensors),
                offsets.data_ptr(),
                output[16:].data_ptr(),
                WIDTH,
                K,
                WIDTH,
                queue[16:].data_ptr(),
                0,
            )
            capacity = fn(p, ROWS, cu, 0)
            torch.cuda.synchronize()
            got = output.cpu().numpy()
            slots = queue.cpu().numpy()
            assert capacity in (cu, ROWS) and slots[16] == count
            assert np.all(got[:16] == SENTINEL) and np.all(got[-16:] == SENTINEL)
            assert np.array_equal(got[16:-16].reshape(ROWS, K), ref + offset), (path, i)
            used = min(count, capacity)
            fresh = set(slots[17 : 17 + used])
            assert len(fresh) == used and fresh <= marked
            assert np.all(slots[:16] == SENTINEL) and np.array_equal(
                slots[17 + used :], prior[17 + used :]
            )
            prior = slots.copy()
        print(
            path.name, sha256(path.read_bytes()).hexdigest(), "ok", capacity, flush=True
        )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) < 2:
        raise SystemExit("Pass .so files and enable Python assertions")
    run([Path(n) for n in sys.argv[1:]])
