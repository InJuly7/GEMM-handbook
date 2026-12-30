"""Diagnostic only: move votes across the aggregation threshold on short rows."""

from pathlib import Path
import ctypes as ct
import numpy as np
import torch
import check_outputs as check

N = 856


def example(n, head, middle):
    c = n // 2
    row = np.zeros(n, dtype=np.float32)
    row[head:64] = 1
    # Keep the pivot zero while changing exactly one adjacent vote.
    row[c - 32 : c + 32] = 1
    row[c : c + min(32, middle)] = 0
    if middle > 32:
        row[c - 32 : c - 32 + middle - 32] = 0
    rest = check.K - int(row.sum())
    row[128 : 128 + rest] = 1
    assert np.count_nonzero(row) == check.K and row[c] == 0
    assert (
        64 - np.count_nonzero(row[:64]),
        64 - np.count_nonzero(row[c - 32 : c + 32]),
    ) == (head, middle)
    return row


def main():
    props = torch.cuda.get_device_properties(0)
    print(props, torch.__version__, np.__version__, flush=True)
    assert "pci_bus_id=192," in str(props) and props.multi_processor_count == 72
    libs = {}
    for name in ["ay3", "bh0", "bj2", "bn1", "e01"]:
        path = Path(name + ".so")
        fn = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL).launch
        fn.argtypes = [check.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        libs[path] = fn
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for n in (8188, 16380):
        for head, middle in [(64, 64), (64, 16), (64, 15), (15, 64), (15, 15)]:
            x = example(n, head, middle)
            assert check.overflow_rows([x])["default"] == set()
            f = check.fixture([x] * N, True, {"default": set()})
            for path, fn in libs.items():
                assert check.check(path, fn, 72, f) == 0
            print("checked", n, head, middle, N * check.K, flush=True)
            for order in range(2):
                keys = list(libs)[:: 1 - 2 * order]
                for path in keys:
                    for _ in range(5):
                        libs[path](f[1], N, 72, 0)
                torch.cuda.synchronize()
                for t in range(13):
                    for repeat in range(2):
                        for path in keys:
                            begin.record()
                            for _ in range(3):
                                libs[path](f[1], N, 72, 0)
                            end.record()
                            end.synchronize()
                            print(
                                "time",
                                n,
                                head,
                                middle,
                                order,
                                path.stem,
                                t,
                                (t + repeat) % 2,
                                begin.elapsed_time(end) * 1000 / 3,
                            )


if __name__ == "__main__":
    main()
