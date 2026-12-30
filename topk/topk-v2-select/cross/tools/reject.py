"""Two bounded negative controls for the discarded compactors. Never benchmark here."""

from pathlib import Path
import ctypes as ct
import hashlib
import torch
import check_outputs as check
from frontier import counterexample


def main():
    examples = [counterexample(), counterexample(1)]
    args = check.fixture(examples, False, check.overflow_rows(examples))
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    for n in (
        ["ak2", "b02"]
        + [f"b{idx}" for idx in range(16, 26)]
        + [f"b{idx}" for idx in range(26, 32)]
    ):
        path = Path(n + ".so")
        lib = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL)
        fn = lib.launch
        fn.argtypes = [check.Params, ct.c_uint, ct.c_uint, ct.c_int]
        fn.restype = ct.c_uint
        expected_bad = n.startswith("b") and 16 <= int(n[1:]) <= 25
        result = "ok"
        try:
            check.check(path, fn, cu, args)
        except ValueError as e:
            if not expected_bad or "row " not in str(e) or ", slot" not in str(e):
                raise
            result = str(e)
        assert expected_bad == (result != "ok"), (n, result)
        print(path, hashlib.sha256(path.read_bytes()).hexdigest(), result, flush=True)


if __name__ == "__main__":
    main()
