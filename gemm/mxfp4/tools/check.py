"""Validate all runs and write one check_step record per edge and scope."""
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

OUT = Path("codex-output/mxfp4")
EDGES = [
    ("scalar", "bits", "quantized-representation"),
    ("bits", "prmt", "packed-fp4-software-decode"),
    ("prmt", "dp4a", "packed-int-dot"),
]


def samples(scope, name, case, tag):
    data = json.loads((OUT / name / f"{scope}-{tag}-{case}.json").read_text())
    if scope == "gemm":
        for phase in ("before", "after"):
            err = data[phase]
            if not (err["exact"] and err["max_abs"] <= (2 if case == "mixed" else 0)
                    and err["rel_l2"] <= (0.003 if case == "mixed" else 0)):
                raise ValueError((name, case, phase))
    elif not data["exact"]:
        raise ValueError((name, case))
    if len(data["us"]) != 7 or min(data["us"]) <= 0:
        raise ValueError("expected seven positive batch means")
    return data["us"]


def edge(scope, parent, child, strategy):
    cases = {}
    for case in ("unit", "mixed"):
        def read(name, tag):
            return samples(scope, name, case, tag)

        noise = max(abs(median(read(name, "aa_rev")) / median(read(name, "aa_fwd")) - 1)
                    for name in (parent, child))
        rounds = [dict(parent_ok=True, child_ok=True, parent_us=read(parent, tag),
                       child_us=read(child, tag)) for tag in ("fwd", "rev")]
        cases[case] = dict(noise=noise, rounds=rounds)
    record = dict(parent=f"../../gemm/mxfp4/kernels/{parent}.cu", child=f"../../gemm/mxfp4/kernels/{child}.cu",
                  strategy=strategy, cases=cases)
    path = OUT / f"{scope}-{parent}-{child}.json"
    path.write_text(json.dumps(record, indent=2))
    cmd = [sys.executable, ".agents/skills/kernel-decompose/scripts/check_step.py",
           str(path), "--case", "unit", "--case", "mixed"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    path.with_suffix(".log").write_text(result.stdout + result.stderr)
    if result.returncode and "未超过噪声" not in result.stderr:
        raise RuntimeError(result.stderr)
    print(path.stem, "PASS" if not result.returncode else "CONTROL")
    print(result.stdout, end="")


if __name__ == "__main__":
    for case in ("unit", "mixed"):
        for tag in ("fwd", "rev", "aa_fwd", "aa_rev"):
            samples("gemm", "original", case, tag)
    for scope in ("gemm", "micro"):
        for args in EDGES:
            edge(scope, *args)
